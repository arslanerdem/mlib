//! Growing one decision tree.
//!
//! The tree's training rows are kept as one array of [`Sample`]s, and
//! every node owns a contiguous range of it. Splitting a node rearranges
//! its range so the samples going left come first, keeping their original
//! order — rows are then always visited in increasing order, which is what
//! memory likes best.

use super::binning::BinnedFeatures;
use super::histogram::{Cut, Histogram, Sample, Targets, Totals};
use super::{Tree, TreeNode};
use crate::random::Rng;
use rayon::prelude::*;

/// The hyper-parameters one tree needs.
pub(crate) struct TreeParams {
    pub max_depth: Option<usize>,
    pub min_samples_leaf: usize,
    /// How many randomly chosen features to try at each split.
    pub features_per_split: usize,
    /// Whether the random choice at each split skips features that are
    /// constant across the node's samples (they cannot split it, so
    /// drawing one wastes the draw). Only the forest turns this on,
    /// and only when its spec asks; see
    /// `mlib-docs/implementation-notes.md` §4n and §4o.
    pub skip_constant_features: bool,
    pub bootstrap: bool,
    /// The features the tree may split on, in increasing order.
    pub features: Vec<usize>,
    /// L2 regularisation (see `histogram.rs`); 0 for none.
    pub l2: f64,
    /// From this many features still to examine, a node's histograms
    /// are filled in one pass over the rows (see
    /// `Histogram::fill_many`). Always `WIDE_FEATURES` in production;
    /// tests set it to 0 or `usize::MAX` to force one way or the other.
    pub wide_features: usize,
    /// The one pass is taken only when the features still to examine
    /// average at most this many bins. Always `FEW_BINS` in production;
    /// tests set it to 0 or `usize::MAX` to force one way or the other.
    pub few_bins: usize,
    /// The one pass is taken only for a node with at least this many
    /// samples. Always `ONE_PASS_SAMPLES` in production; tests set it
    /// to 0 or `usize::MAX` to force one way or the other.
    pub one_pass_samples: usize,
    /// The one pass is taken only when the rayon pool the fit runs on
    /// has at most this many threads: with more cores the per-feature
    /// fill parallelises over the features and wins. Always
    /// `ONE_PASS_THREADS` in production; tests set it to 0 or
    /// `usize::MAX` to force one way or the other.
    pub one_pass_threads: usize,
    /// Which features hold category codes and are split on sets of
    /// categories, one entry per feature in feature order.
    pub categorical_features: Vec<bool>,
    /// Whether the tree may spread its own work over the cores. Turn it
    /// off when many trees are grown at the same time.
    pub parallel: bool,
}

impl TreeParams {
    /// Whether a node with this many features still to examine, this
    /// many bins per feature on average, and this many samples fills
    /// its histograms in one pass over the rows. The one pass only pays
    /// when the node is big, the feature set is wide, the features
    /// are mostly low-cardinality, and few threads are available —
    /// with many cores the per-feature fill parallelises over the
    /// features and wins; see `mlib-docs/implementation-notes.md` §4i
    /// for the measurements behind the thresholds.
    fn one_pass_for(&self, n_candidates: usize, mean_bins: usize, n_samples: usize, n_threads: usize) -> bool {
        n_candidates >= self.wide_features
            && mean_bins <= self.few_bins
            && n_samples >= self.one_pass_samples
            && n_threads <= self.one_pass_threads
    }
}

/// The codes set in a category mask, in increasing order.
fn mask_codes(mask: &[u64; 4]) -> Vec<u32> {
    let mut codes = Vec::new();
    for (word, &bits) in mask.iter().enumerate() {
        let mut remaining = bits;
        while remaining != 0 {
            let bit = remaining.trailing_zeros();
            remaining &= remaining - 1; // clears the lowest set bit
            codes.push((word * 64) as u32 + bit);
        }
    }
    codes
}

/// Grow one tree. Returns the tree and each feature's gain: the total
/// improvement in the quality score from the splits made on it.
pub(crate) fn grow_tree(
    binned: &BinnedFeatures,
    targets: &Targets,
    sample_weights: Option<&[f64]>,
    params: &TreeParams,
    rng: Rng,
) -> (Tree, Vec<f64>) {
    let mut builder = TreeBuilder::new(binned, targets, sample_weights, params, rng);
    builder.grow();

    let tree = Tree::new(builder.nodes, builder.leaf_values, targets.n_channels(), builder.category_sets);
    (tree, builder.importances)
}

/// A split must beat the unsplit node's score by more than rounding noise.
const MIN_IMPROVEMENT: f64 = 1.0 + 1e-10;

/// When a node has at least this many (samples × features) to examine,
/// its features are examined in parallel.
const PARALLEL_WORK: usize = 60_000;

/// A node with at least this many samples is rearranged in parallel.
const PARALLEL_PARTITION: usize = 50_000;

/// A node with at least this many samples keeps its histograms so that
/// its children can reuse them (see `TreeBuilder::child_histograms`).
/// Below this, filling a fresh histogram is cheaper than keeping one.
const KEEP_HISTOGRAMS: usize = 1024;

/// A node with at least this many features still to examine fills its
/// histograms in one pass over the rows instead of one feature at a
/// time (see `Histogram::fill_many`) — provided its features average
/// at most `FEW_BINS` bins and it has at least `ONE_PASS_SAMPLES`
/// samples. Measured on this machine; see
/// `mlib-docs/implementation-notes.md` §4i.
pub(crate) const WIDE_FEATURES: usize = 32;

/// The most bins per feature, on average over the features still to
/// examine, for which the one pass is taken. Above this the histograms
/// are wide enough that filling them together spills out of the
/// fastest cache. Measured on this machine; see §4i.
pub(crate) const FEW_BINS: usize = 64;

/// The fewest samples a node needs for the one pass to be taken.
/// Below this, one pass over the rows saves too little to cover the
/// extra bookkeeping. Measured on this machine; see §4i.
pub(crate) const ONE_PASS_SAMPLES: usize = 150_000;

/// The most threads in the rayon pool for which the one pass is
/// taken. The one pass wins by keeping the touched histogram cells
/// in the fastest cache; the per-feature fill wins by spreading the
/// features over the cores, so once the pool has more than a couple
/// of threads the per-feature fill is faster. The one pass won on a
/// 1.5-CPU machine and lost on a 10-core one; see §4i.
pub(crate) const ONE_PASS_THREADS: usize = 2;

/// The most features one thread fills at once in the one-pass fill:
/// four single-channel histograms (24 KiB) fit in the fastest cache
/// with room for the samples and the bin codes. More chunks than
/// threads is fine; rayon balances them.
const ONE_PASS_CHUNK: usize = 4;

/// A node waiting to be built: it owns `samples[start..end]`.
struct PendingNode {
    index: usize,
    start: usize,
    end: usize,
    depth: usize,
    /// Totals over the node's samples.
    totals: Totals,
    /// The first `n_constant` entries of `feature_order` are features
    /// already known to have a single value across this node's samples.
    n_constant: usize,
    /// One filled histogram per feature (indexed by feature), when they
    /// were prepared ahead; only the features not known to be constant
    /// are filled. `None` means: fill them when the node is examined.
    histograms: Option<Vec<Histogram>>,
}

struct Split {
    feature: usize,
    bin: u8,
    /// Whether samples whose value for the feature is missing go left.
    missing_left: bool,
    score: f64,
    /// For a categorical feature: the bins (category codes) that go
    /// left, as a mask. `None` for a numeric split.
    left_set: Option<[u64; 4]>,
}

impl Split {
    fn new(feature: usize, cut: Cut) -> Split {
        Split { feature, bin: cut.bin, missing_left: cut.missing_left, score: cut.score, left_set: cut.left_set }
    }
}

struct TreeBuilder<'a> {
    binned: &'a BinnedFeatures,
    targets: &'a Targets,
    params: &'a TreeParams,
    /// The channels whose means order a categorical feature's bins
    /// for the split search, tried in this order. One channel's
    /// order is exact for a single regression target (channel 0)
    /// and for two classes (channel 1 — the channels are
    /// complements, so either order finds the same cuts). With
    /// several channels every channel gets an ordering and the
    /// best cut over all of them wins (one-vs-rest).
    order_channels: Vec<usize>,
    rng: Rng,
    /// The rows in this tree's sample, in row order within every node.
    samples: Vec<Sample>,
    /// Working space for `partition`, as long as `samples`.
    scratch: Vec<Sample>,
    nodes: Vec<TreeNode>,
    leaf_values: Vec<f64>,
    /// The category sets of the categorical splits made so far, in
    /// the order their nodes were built.
    category_sets: Vec<Vec<u32>>,
    importances: Vec<f64>,
    histogram: Histogram,
    /// Emptied histogram sets waiting to be reused, so that large nodes
    /// do not allocate new ones.
    spare_histograms: Vec<Vec<Histogram>>,
    /// All feature indices, reordered as the tree grows. A feature with a
    /// single value across a node's samples cannot split that node or any
    /// node below it, so such features are moved to the front and each
    /// node records how many there are (`PendingNode::n_constant`).
    feature_order: Vec<usize>,
}

impl<'a> TreeBuilder<'a> {
    fn new(
        binned: &'a BinnedFeatures,
        targets: &'a Targets,
        sample_weights: Option<&[f64]>,
        params: &'a TreeParams,
        mut rng: Rng,
    ) -> TreeBuilder<'a> {
        let n_rows = binned.bins(0).len();
        let weight_of = |row: usize| sample_weights.map_or(1.0, |weights| weights[row]);

        // Rows with zero weight cannot influence the tree; leave them out.
        let usable: Vec<u32> = (0..n_rows).filter(|&row| weight_of(row) > 0.0).map(|row| row as u32).collect();
        // Per row: how many times it is in this tree's sample.
        let mut count = vec![0.0; n_rows];
        if params.bootstrap {
            for _ in 0..usable.len() {
                count[usable[rng.below(usable.len())] as usize] += 1.0;
            }
        } else {
            usable.iter().for_each(|&row| count[row as usize] = 1.0);
        }
        let in_sample: Vec<u32> = usable.into_iter().filter(|&row| count[row as usize] > 0.0).collect();
        let sample_of = |&row: &u32| {
            let count = count[row as usize];
            let (weight, target) = (count * weight_of(row as usize), targets.of_row(row as usize));
            Sample { weight, target, row, count: count as u32 }
        };
        let samples: Vec<Sample> = in_sample.par_iter().map(sample_of).collect();

        // Two classes are complements: channel 1's order is channel
        // 0's reversed, so one ordering finds every cut the other
        // would. Anything else tries every channel in turn.
        let order_channels = match targets {
            Targets::Classes { n_classes: 2, .. } => vec![1],
            _ => (0..targets.n_channels()).collect(),
        };

        TreeBuilder {
            binned,
            targets,
            params,
            order_channels,
            rng,
            scratch: samples.clone(),
            samples,
            nodes: Vec::new(),
            leaf_values: Vec::new(),
            category_sets: Vec::new(),
            importances: vec![0.0; binned.n_features()],
            histogram: targets.histogram(),
            spare_histograms: Vec::new(),
            feature_order: params.features.clone(),
        }
    }

    fn grow(&mut self) {
        // Every node is reserved as a placeholder and filled in when built.
        let placeholder = TreeNode::leaf(0);
        self.nodes.push(placeholder.clone());
        let root = PendingNode {
            index: 0,
            start: 0,
            end: self.samples.len(),
            depth: 0,
            totals: self.targets.totals(&self.samples),
            n_constant: 0,
            histograms: None,
        };
        let mut pending = vec![root];

        while let Some(mut node) = pending.pop() {
            let (split, n_constant) = if self.may_split(node.depth, &node.totals) && !self.is_pure(&node) {
                self.best_split(&mut node)
            } else {
                (None, node.n_constant)
            };
            let Some(split) = split else {
                let leaf_number = self.leaf_values.len() / self.targets.n_channels();
                self.leaf_values.extend(self.targets.leaf_prediction(&node.totals, self.params.l2));
                self.nodes[node.index] = TreeNode::leaf(leaf_number);
                if let Some(histograms) = node.histograms.take() {
                    self.recycle(histograms);
                }
                continue;
            };

            self.importances[split.feature] += split.score - node.totals.score(self.params.l2);
            let middle = node.start + self.partition(&node, &split);
            // The two children sit next to each other: left, then right.
            let left = self.nodes.len();
            self.nodes.push(placeholder.clone());
            self.nodes.push(placeholder.clone());
            self.nodes[node.index] = match split.left_set {
                Some(mask) => {
                    let set_index = self.category_sets.len();
                    self.category_sets.push(mask_codes(&mask));
                    TreeNode::category_split(split.feature, set_index, left, split.missing_left)
                }
                None => {
                    let threshold = self.binned.threshold(split.feature, split.bin);
                    TreeNode::split(split.feature, threshold, left, split.missing_left)
                }
            };
            // Add up one side; the other is what remains of the node's totals.
            let left_totals = self.targets.totals(&self.samples[node.start..middle]);
            let right_totals = node.totals.without(&left_totals);
            let depth = node.depth + 1;
            let mut left_node = PendingNode {
                index: left,
                start: node.start,
                end: middle,
                depth,
                totals: left_totals,
                n_constant,
                histograms: None,
            };
            let mut right_node = PendingNode {
                index: left + 1,
                start: middle,
                end: node.end,
                depth,
                totals: right_totals,
                n_constant,
                histograms: None,
            };
            if let Some(histograms) = node.histograms.take() {
                self.child_histograms(histograms, &mut left_node, &mut right_node);
            }
            pending.push(right_node);
            pending.push(left_node);
        }
    }

    /// Whether a node at this depth with these totals is allowed to split.
    fn may_split(&self, depth: usize, totals: &Totals) -> bool {
        let depth_allows = self.params.max_depth.is_none_or(|max_depth| depth < max_depth);
        depth_allows && totals.count >= 2.0 * self.params.min_samples_leaf as f64
    }

    /// Whether a node is large enough to keep its histograms for its children.
    fn keeps_histograms(&self, node: &PendingNode) -> bool {
        node.end - node.start >= KEEP_HISTOGRAMS && self.may_split(node.depth, &node.totals)
    }

    /// Fill one histogram per feature the node could still split on.
    /// A big node with many mostly low-cardinality features fills them
    /// all in one pass over the rows; anything else fills each one on
    /// its own. Either way the histograms come out the same; only the
    /// speed differs.
    fn fill_histograms(&self, histograms: &mut [Histogram], node: &PendingNode) {
        let samples = &self.samples[node.start..node.end];
        let mut is_candidate = vec![false; histograms.len()];
        self.feature_order[node.n_constant..].iter().for_each(|&feature| is_candidate[feature] = true);
        let candidates = &self.feature_order[node.n_constant..];
        let n_candidates = candidates.len();
        // The mean rounds down, by less than one bin; immaterial next
        // to the threshold. With no candidates there is nothing to
        // fill, and the mean is never used.
        let total_bins: usize = candidates.iter().map(|&feature| self.binned.n_bins(feature)).sum();
        let mean_bins = total_bins.checked_div(n_candidates).unwrap_or(0);
        if self.params.one_pass_for(n_candidates, mean_bins, samples.len(), rayon::current_num_threads()) {
            self.fill_histograms_one_pass(histograms, &is_candidate, samples);
        } else {
            self.fill_histograms_per_feature(histograms, &is_candidate, samples);
        }
    }

    /// Fill each candidate's histogram on its own, in parallel when
    /// there is enough work.
    fn fill_histograms_per_feature(&self, histograms: &mut [Histogram], is_candidate: &[bool], samples: &[Sample]) {
        let fill = |(feature, histogram): (usize, &mut Histogram)| {
            if is_candidate[feature] {
                histogram.fill(self.binned.bins(feature), samples, self.targets);
            }
        };
        if self.params.parallel && samples.len() * histograms.len() >= PARALLEL_WORK {
            histograms.par_iter_mut().enumerate().for_each(fill);
        } else {
            histograms.iter_mut().enumerate().for_each(fill);
        }
    }

    /// Fill all the candidates' histograms in one pass over the rows.
    /// In parallel, the features are split into one chunk per thread,
    /// so each thread makes its own pass over the rows for its own
    /// features — and every histogram is still filled by one thread, in
    /// row order, so the result is the same on any number of cores.
    fn fill_histograms_one_pass(&self, histograms: &mut [Histogram], is_candidate: &[bool], samples: &[Sample]) {
        let mut features: Vec<(&mut Histogram, &[u8])> = histograms
            .iter_mut()
            .enumerate()
            .filter(|(feature, _)| is_candidate[*feature])
            .map(|(feature, histogram)| (histogram, self.binned.bins(feature)))
            .collect();
        if self.params.parallel && samples.len() * features.len() >= PARALLEL_WORK {
            let per_thread = features.len().div_ceil(rayon::current_num_threads()).min(ONE_PASS_CHUNK);
            features
                .par_chunks_mut(per_thread)
                .for_each(|features| Histogram::fill_many(features, samples, self.targets));
        } else {
            Histogram::fill_many(&mut features, samples, self.targets);
        }
    }

    /// An empty set of histograms, one per feature.
    fn empty_histograms(&mut self) -> Vec<Histogram> {
        let targets = self.targets;
        let new = || (0..self.binned.n_features()).map(|_| targets.histogram()).collect();
        self.spare_histograms.pop().unwrap_or_else(new)
    }

    /// Empty a set of histograms and keep it for reuse.
    fn recycle(&mut self, mut histograms: Vec<Histogram>) {
        histograms.iter_mut().for_each(Histogram::clear);
        self.spare_histograms.push(histograms);
    }

    /// Hand a split node's histograms on to its children.
    ///
    /// Every sample of the parent went to exactly one child, so
    /// `parent = left + right` in every bin. Only the smaller child's
    /// histograms are filled by visiting its samples; the larger child's
    /// are what is left after taking those out of the parent's. That at
    /// least halves the work of the most expensive step in growing a tree.
    fn child_histograms(&mut self, parent: Vec<Histogram>, left: &mut PendingNode, right: &mut PendingNode) {
        let (smaller, larger) =
            if left.end - left.start <= right.end - right.start { (left, right) } else { (right, left) };
        let (smaller_keeps, larger_keeps) = (self.keeps_histograms(smaller), self.keeps_histograms(larger));
        if !larger_keeps {
            // The smaller child is then too small to keep any either.
            return self.recycle(parent);
        }
        let mut of_smaller = self.empty_histograms();
        self.fill_histograms(&mut of_smaller, smaller);
        let mut of_larger = parent;
        for (remaining, part) in of_larger.iter_mut().zip(&of_smaller) {
            remaining.subtract(part);
        }
        larger.histograms = Some(of_larger);
        if smaller_keeps {
            smaller.histograms = Some(of_smaller);
        } else {
            self.recycle(of_smaller);
        }
    }

    /// Whether all of a node's samples share one target, so that no split
    /// could improve it.
    fn is_pure(&self, node: &PendingNode) -> bool {
        let samples = &self.samples[node.start..node.end];
        samples.iter().all(|sample| self.targets.same(sample, &samples[0]))
    }

    /// The best cut of one feature at a node, read from its filled
    /// histogram: the ordered search for a categorical feature, the
    /// plain scan for a numeric one.
    fn best_cut_for(
        &self,
        histogram: &Histogram,
        feature: usize,
        node: &PendingNode,
        score_to_beat: f64,
    ) -> Option<Cut> {
        let (min_samples_leaf, l2) = (self.params.min_samples_leaf as f64, self.params.l2);
        let missing_bin = self.binned.missing_bin(feature);
        if self.params.categorical_features[feature] {
            histogram.best_categorical_cut(
                &node.totals,
                min_samples_leaf,
                score_to_beat,
                l2,
                missing_bin,
                &self.order_channels,
            )
        } else {
            histogram.best_cut(&node.totals, min_samples_leaf, score_to_beat, l2, missing_bin)
        }
    }

    /// The best split of a node, together with the number of features
    /// now known to be constant across its samples.
    fn best_split(&mut self, node: &mut PendingNode) -> (Option<Split>, usize) {
        if self.params.features_per_split < self.feature_order.len() {
            return if self.params.skip_constant_features {
                self.best_split_over_random_features_skipping_constants(node)
            } else {
                self.best_split_over_random_features(node)
            };
        }
        if node.histograms.is_none() && self.keeps_histograms(node) {
            // Only the root arrives here: every other large node was
            // given its histograms when its parent was split.
            let mut histograms = self.empty_histograms();
            self.fill_histograms(&mut histograms, node);
            node.histograms = Some(histograms);
        }
        match &node.histograms {
            Some(histograms) => self.best_split_from_histograms(node, histograms),
            None => self.best_split_over_all_features(node),
        }
    }

    /// The best split over every feature, read from histograms that are
    /// already filled.
    fn best_split_from_histograms(&mut self, node: &PendingNode, histograms: &[Histogram]) -> (Option<Split>, usize) {
        let l2 = self.params.l2;
        let mut best: Option<Split> = None;
        let mut score_to_beat = node.totals.score(l2) * MIN_IMPROVEMENT;
        let mut n_constant = node.n_constant;
        for position in node.n_constant..self.feature_order.len() {
            let feature = self.feature_order[position];
            let histogram = &histograms[feature];
            if histogram.n_occupied_bins() == 1 {
                self.feature_order.swap(position, n_constant);
                n_constant += 1;
            } else if let Some(cut) = self.best_cut_for(histogram, feature, node, score_to_beat) {
                // On equal scores the first feature examined wins.
                score_to_beat = cut.score;
                best = Some(Split::new(feature, cut));
            }
        }
        (best, n_constant)
    }

    /// Examine every feature that could split a small node, filling a
    /// histogram for each in turn. For a large node the features are
    /// examined in parallel.
    fn best_split_over_all_features(&mut self, node: &PendingNode) -> (Option<Split>, usize) {
        let samples = &self.samples[node.start..node.end];
        let (binned, targets) = (self.binned, self.targets);
        let (min_samples_leaf, l2) = (self.params.min_samples_leaf as f64, self.params.l2);
        let score_to_beat = node.totals.score(l2) * MIN_IMPROVEMENT;

        // `None`: the feature is constant here. Otherwise its best cut, if it has one.
        let categorical_features = &self.params.categorical_features;
        let order_channels = &self.order_channels;
        let examine = |histogram: &mut Histogram, feature: &usize| {
            histogram.fill(binned.bins(*feature), samples, targets);
            let varies = histogram.n_occupied_bins() > 1;
            let missing_bin = binned.missing_bin(*feature);
            let found = varies.then(|| {
                if categorical_features[*feature] {
                    histogram.best_categorical_cut(
                        &node.totals,
                        min_samples_leaf,
                        score_to_beat,
                        l2,
                        missing_bin,
                        order_channels,
                    )
                } else {
                    histogram.best_cut(&node.totals, min_samples_leaf, score_to_beat, l2, missing_bin)
                }
            });
            histogram.clear();
            found
        };
        let candidates = &self.feature_order[node.n_constant..];
        let examined: Vec<Option<Option<Cut>>> =
            if self.params.parallel && samples.len() * candidates.len() >= PARALLEL_WORK {
                candidates.par_iter().map_init(|| targets.histogram(), examine).collect()
            } else {
                candidates.iter().map(|feature| examine(&mut self.histogram, feature)).collect()
            };

        let mut best: Option<Split> = None;
        let mut n_constant = node.n_constant;
        for (position, found) in (node.n_constant..).zip(examined) {
            match found {
                None => {
                    self.feature_order.swap(position, n_constant);
                    n_constant += 1;
                }
                // On equal scores the first feature examined wins.
                Some(Some(cut)) if best.as_ref().is_none_or(|best| cut.score > best.score) => {
                    best = Some(Split::new(self.feature_order[position], cut));
                }
                Some(_) => {}
            }
        }
        (best, n_constant)
    }

    /// Try a random subset of features and return the best split found.
    ///
    /// Features are drawn without replacement, and every draw counts
    /// towards `features_per_split`. If no valid split has been found by
    /// then, drawing continues until one is or the features run out (the
    /// same rule scikit-learn uses).
    ///
    /// During the search `feature_order` has three parts:
    ///
    /// ```text
    /// [ constant here | not yet examined | examined, not constant ]
    ///   0..n_constant   n_constant..end    end..
    /// ```
    fn best_split_over_random_features(&mut self, node: &PendingNode) -> (Option<Split>, usize) {
        let l2 = self.params.l2;
        let mut best: Option<Split> = None;
        let mut score_to_beat = node.totals.score(l2) * MIN_IMPROVEMENT;

        let mut n_constant = node.n_constant;
        let mut end = self.feature_order.len();
        // Features the node inherited as constant and that no draw has hit yet.
        let mut undrawn_constants = node.n_constant;
        let mut draws = 0;

        while end > n_constant && (draws < self.params.features_per_split || best.is_none()) {
            draws += 1;
            let pick = self.rng.below(undrawn_constants + end - n_constant);
            if pick < undrawn_constants {
                // Drew a feature already known to be constant: nothing to examine.
                undrawn_constants -= 1;
                continue;
            }
            let position = n_constant + pick - undrawn_constants;
            let feature = self.feature_order[position];

            let samples = &self.samples[node.start..node.end];
            self.histogram.fill(self.binned.bins(feature), samples, self.targets);
            if self.histogram.n_occupied_bins() == 1 {
                self.feature_order.swap(position, n_constant);
                n_constant += 1;
            } else {
                end -= 1;
                self.feature_order.swap(position, end);
                if let Some(cut) = self.best_cut_for(&self.histogram, feature, node, score_to_beat) {
                    score_to_beat = cut.score;
                    best = Some(Split::new(feature, cut));
                }
            }
            self.histogram.clear();
        }
        (best, n_constant)
    }

    /// Try a random subset of the features that can split the node and
    /// return the best split found. Like
    /// `best_split_over_random_features`, except that the features
    /// constant across the node's samples are found first and never
    /// drawn, so every draw lands on a feature that can split. On data
    /// with many binary features most draws are wasted without this;
    /// see `mlib-docs/implementation-notes.md` §4n for the measurements.
    ///
    /// Constancy comes from the node's histograms when it has them
    /// (one occupied bin); a large node fills them first, as in
    /// `best_split`, and its children inherit them. A small node pays
    /// a scan of the bin codes instead, stopping at the second
    /// distinct code in each feature. Either way the answer is the
    /// same: a feature is constant here exactly when its samples all
    /// share one bin.
    ///
    /// During the search `feature_order` has the same three parts as
    /// in `best_split_over_random_features`:
    ///
    /// ```text
    /// [ constant here | not yet examined | examined, not constant ]
    ///   0..n_constant   n_constant..end    end..
    /// ```
    fn best_split_over_random_features_skipping_constants(&mut self, node: &mut PendingNode) -> (Option<Split>, usize) {
        let l2 = self.params.l2;
        let mut best: Option<Split> = None;
        let mut score_to_beat = node.totals.score(l2) * MIN_IMPROVEMENT;

        if node.histograms.is_none() && self.keeps_histograms(node) {
            // Only the root arrives here without histograms of its own:
            // every other large node was given its histograms when its
            // parent was split.
            let mut histograms = self.empty_histograms();
            self.fill_histograms(&mut histograms, node);
            node.histograms = Some(histograms);
        }

        // Find the features constant across the node's samples and
        // move them behind `n_constant`, where no draw can reach them.
        let mut n_constant = node.n_constant;
        match &node.histograms {
            Some(histograms) => {
                for position in node.n_constant..self.feature_order.len() {
                    let feature = self.feature_order[position];
                    if histograms[feature].n_occupied_bins() == 1 {
                        self.feature_order.swap(position, n_constant);
                        n_constant += 1;
                    }
                }
            }
            None => {
                let samples = &self.samples[node.start..node.end];
                for position in node.n_constant..self.feature_order.len() {
                    let feature = self.feature_order[position];
                    let bins = self.binned.bins(feature);
                    let first = bins[samples[0].row as usize];
                    if samples.iter().all(|sample| bins[sample.row as usize] == first) {
                        self.feature_order.swap(position, n_constant);
                        n_constant += 1;
                    }
                }
            }
        }

        // Draw from the features that can split. As without the skip,
        // drawing continues past `features_per_split` until a valid
        // split is found or the features run out.
        let mut end = self.feature_order.len();
        let mut draws = 0;
        while end > n_constant && (draws < self.params.features_per_split || best.is_none()) {
            draws += 1;
            let position = n_constant + self.rng.below(end - n_constant);
            let feature = self.feature_order[position];
            end -= 1;
            self.feature_order.swap(position, end);

            let cut = match &node.histograms {
                Some(histograms) => self.best_cut_for(&histograms[feature], feature, node, score_to_beat),
                None => {
                    let samples = &self.samples[node.start..node.end];
                    self.histogram.fill(self.binned.bins(feature), samples, self.targets);
                    let cut = self.best_cut_for(&self.histogram, feature, node, score_to_beat);
                    self.histogram.clear();
                    cut
                }
            };
            if let Some(cut) = cut {
                score_to_beat = cut.score;
                best = Some(Split::new(feature, cut));
            }
        }
        (best, n_constant)
    }

    /// Rearrange a node's samples so those going left come first, keeping
    /// the order within each side. Returns how many go left.
    ///
    /// The samples are copied to their new places in `scratch` and then
    /// copied back. A large node is handled as several chunks in
    /// parallel: once it is known how many samples of each chunk go left,
    /// every chunk has its own two stretches of `scratch` to write to.
    fn partition(&mut self, node: &PendingNode, split: &Split) -> usize {
        let bins = self.binned.bins(split.feature);
        if let Some(mask) = split.left_set {
            // A categorical split: the samples whose code is in the
            // left set go left, plus the missing ones when the split
            // sends them there. Bins are codes for such a feature.
            let missing_bin = self.binned.missing_bin(split.feature);
            return self.partition_by(node, |sample| {
                let bin = bins[sample.row as usize];
                mask[bin as usize / 64] >> (bin % 64) & 1 == 1 || (split.missing_left && Some(bin) == missing_bin)
            });
        }
        let cut = split.bin;
        match self.binned.missing_bin(split.feature) {
            // Missing values sit in the last bin, above the cut; this
            // split wants them on the left all the same.
            Some(missing_bin) if split.missing_left => self.partition_by(node, |sample| {
                let bin = bins[sample.row as usize];
                bin <= cut || bin == missing_bin
            }),
            _ => self.partition_by(node, |sample| bins[sample.row as usize] <= cut),
        }
    }

    /// `partition`, with the test for "goes left" given, so that each
    /// test gets its own copy of the loops.
    #[inline(always)]
    fn partition_by(&mut self, node: &PendingNode, goes_left: impl Fn(&Sample) -> bool + Sync) -> usize {
        // Copy a run of samples into the space reserved for each side.
        let move_apart = |samples: &[Sample], left: &mut [Sample], right: &mut [Sample]| {
            let (mut left, mut right) = (left.iter_mut(), right.iter_mut());
            for sample in samples {
                // Invariant: each side has exactly as much space as samples going there.
                *(if goes_left(sample) { left.next() } else { right.next() }).unwrap() = *sample;
            }
        };

        let samples = &mut self.samples[node.start..node.end];
        let scratch = &mut self.scratch[node.start..node.end];
        if !self.params.parallel || samples.len() < PARALLEL_PARTITION {
            let n_left = samples.iter().filter(|sample| goes_left(sample)).count();
            let (left, right) = scratch.split_at_mut(n_left);
            move_apart(samples, left, right);
            samples.copy_from_slice(scratch);
            return n_left;
        }

        let chunk = samples.len().div_ceil(rayon::current_num_threads());
        let n_left_per_chunk: Vec<usize> =
            samples.par_chunks(chunk).map(|chunk| chunk.iter().filter(|sample| goes_left(sample)).count()).collect();
        let n_left = n_left_per_chunk.iter().sum();

        // Hand every chunk its own stretch of each side.
        let (mut left_space, mut right_space) = scratch.split_at_mut(n_left);
        let mut jobs = Vec::new();
        for (chunk, n_left) in samples.chunks(chunk).zip(n_left_per_chunk) {
            let (left, rest) = left_space.split_at_mut(n_left);
            left_space = rest;
            let (right, rest) = right_space.split_at_mut(chunk.len() - n_left);
            right_space = rest;
            jobs.push((chunk, left, right));
        }
        jobs.into_par_iter().for_each(|(chunk, left, right)| move_apart(chunk, left, right));
        samples.par_chunks_mut(chunk).zip(scratch.par_chunks(chunk)).for_each(|(to, from)| to.copy_from_slice(from));
        n_left
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    /// Random data: the target is a curve in the first five features,
    /// the rest are noise. `missing` blanks one value in ten.
    fn test_data(n_rows: usize, n_features: usize, missing: bool) -> (Array2<f64>, Array2<f64>) {
        let mut rng = Rng::new(3, 0);
        let mut uniform = move || rng.next_u64() as f64 / u64::MAX as f64;
        let mut x = Array2::from_shape_fn((n_rows, n_features), |_| uniform() + uniform() + uniform() - 1.5);
        let signal =
            |x: &Array2<f64>, i: usize| x[[i, 0]] * x[[i, 1]] + x[[i, 2]].sin() + (x[[i, 3]] - x[[i, 4]]).abs() - 0.6;
        let y = Array2::from_shape_fn((n_rows, 1), |(i, _)| signal(&x, i));
        if missing {
            x.mapv_inplace(|value| if uniform() < 0.1 { f64::NAN } else { value });
        }
        (x, y)
    }

    fn params_for(
        n_features: usize,
        wide_features: usize,
        few_bins: usize,
        one_pass_samples: usize,
        one_pass_threads: usize,
        parallel: bool,
    ) -> TreeParams {
        TreeParams {
            max_depth: Some(6),
            min_samples_leaf: 20,
            features_per_split: n_features,
            skip_constant_features: false,
            bootstrap: false,
            features: (0..n_features).collect(),
            l2: 0.0,
            wide_features,
            few_bins,
            one_pass_samples,
            one_pass_threads,
            categorical_features: vec![false; n_features],
            parallel,
        }
    }

    /// Grow one tree on the data, forcing one way of filling the
    /// histograms: `true` always takes the one pass, `false` never does.
    fn grow_forced(
        x: &Array2<f64>,
        y: &Array2<f64>,
        classify: bool,
        one_pass: bool,
        parallel: bool,
    ) -> (Tree, Vec<f64>) {
        let binned = BinnedFeatures::with_categorical(x, &[]);
        let targets = if classify {
            let index_of_row: Vec<Vec<u32>> = vec![y.column(0).iter().map(|&value| (value > 0.0) as u32).collect()];
            Targets::classes(index_of_row, &[2])
        } else {
            Targets::values(y)
        };
        let (wide_features, few_bins, one_pass_samples, one_pass_threads) =
            if one_pass { (0, usize::MAX, 0, usize::MAX) } else { (usize::MAX, 0, usize::MAX, 0) };
        let params = params_for(x.ncols(), wide_features, few_bins, one_pass_samples, one_pass_threads, parallel);
        grow_tree(&binned, &targets, None, &params, Rng::new(0, 0))
    }

    /// The two ways of filling the histograms must grow the same tree:
    /// the same splits, the same predictions, the same saved bytes.
    #[test]
    fn one_pass_and_per_feature_grow_the_same_tree() {
        // (rows, features, parallel): the wide rows and the 8,000-row
        // narrow case take the parallel branch; the 2,000-row narrow
        // case stays serial.
        let shapes = [(2_000, 8, false), (8_000, 8, true), (2_000, 60, false), (2_000, 60, true)];
        for (n_rows, n_features, parallel) in shapes {
            for classify in [false, true] {
                for missing in [false, true] {
                    let (x, y) = test_data(n_rows, n_features, missing);
                    let (one_pass, one_pass_gains) = grow_forced(&x, &y, classify, true, parallel);
                    let (per_feature, per_feature_gains) = grow_forced(&x, &y, classify, false, parallel);
                    assert_eq!(one_pass, per_feature, "the trees must agree");
                    assert_eq!(one_pass_gains, per_feature_gains, "the gains must agree");
                    let predict = |tree: &Tree| crate::tree::sum_tree_predictions(std::slice::from_ref(tree), &x);
                    assert_eq!(predict(&one_pass), predict(&per_feature), "the predictions must agree");
                    let saved = |tree: &Tree| serde_json::to_string(tree).expect("a tree must be saveable");
                    assert_eq!(saved(&one_pass), saved(&per_feature), "the saved bytes must agree");
                }
            }
        }
    }

    #[test]
    fn one_pass_is_chosen_by_features_bins_samples_and_threads() {
        let params = params_for(64, WIDE_FEATURES, FEW_BINS, ONE_PASS_SAMPLES, ONE_PASS_THREADS, false);
        let (n, bins, samples, threads) = (WIDE_FEATURES, FEW_BINS, ONE_PASS_SAMPLES, ONE_PASS_THREADS);
        assert!(params.one_pass_for(n, bins, samples, threads), "at all four thresholds the one pass is taken");
        assert!(!params.one_pass_for(n - 1, bins, samples, threads), "one fewer feature stays per-feature");
        assert!(!params.one_pass_for(n, bins + 1, samples, threads), "one more bin per feature stays per-feature");
        assert!(!params.one_pass_for(n, bins, samples - 1, threads), "one fewer sample stays per-feature");
        assert!(!params.one_pass_for(n, bins, samples, threads + 1), "one more thread stays per-feature");
    }
}
