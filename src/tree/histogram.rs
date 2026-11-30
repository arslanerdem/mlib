//! Split finding by histogram: the one dense, regular piece of tree
//! building.
//!
//! This file is deliberately a small, self-contained boundary — it is the
//! seam where a GPU implementation could slot in later.
//!
//! One formula serves both tasks. Give every sample a target vector
//! (one-hot class for classification, the value for regression; with
//! several targets, each target's vector side by side); then the
//! quality of a group of samples is `sum_k (S_k)^2 / W`, where `S_k` is
//! the weighted sum of channel `k` and `W` the total weight. Maximising
//! that score over the two sides of a split minimises Gini impurity
//! (classification) or variance (regression).
//!
//! Gradient boosting can ask for L2 regularisation: a number `l2` is
//! added to `W` wherever a sum is divided by it. A group with little
//! weight then scores less and predicts closer to zero, so the tree is
//! slower to trust a handful of rows. Everywhere else `l2` is 0 and
//! changes nothing.

use super::binning::MAX_BINS;
use ndarray::{Array2, ArrayView1};

/// What a tree learns to predict, per row.
pub enum Targets {
    /// Classification: the class index of each row.
    Classes { class_of_row: Vec<u32>, n_classes: usize },
    /// Classification on several targets. Every class of every target
    /// has a channel of its own, the targets side by side.
    SeveralClasses {
        /// Row after row, `n_targets` channel numbers each: the channel
        /// of the row's class for every target.
        channels: Vec<u32>,
        n_targets: usize,
        n_channels: usize,
    },
    /// Regression on one or several targets.
    Values {
        /// Row after row, `n_targets` numbers each: `(value - mean) / scale`.
        /// Subtracting the mean keeps the sums numerically well-behaved;
        /// dividing by the scale lets targets with different units count
        /// equally when a split is chosen.
        values: Vec<f64>,
        n_targets: usize,
        /// Per target.
        means: Vec<f64>,
        scales: Vec<f64>,
    },
}

impl Targets {
    /// Regression targets from a (rows × targets) matrix. Several targets
    /// are each scaled by their standard deviation; a single target needs
    /// no scaling, because it has nothing to be balanced against.
    pub fn values(y: &Array2<f64>) -> Targets {
        let n_targets = y.ncols();
        let means: Vec<f64> =
            y.columns().into_iter().map(|column| column.iter().sum::<f64>() / column.len() as f64).collect();
        let scale_of = |(column, mean): (ArrayView1<f64>, &f64)| {
            let variance = column.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / column.len() as f64;
            // A constant target has no spread to scale by.
            if n_targets == 1 || variance == 0.0 {
                1.0
            } else {
                variance.sqrt()
            }
        };
        let scales: Vec<f64> = y.columns().into_iter().zip(&means).map(scale_of).collect();
        let standardised = y.rows().into_iter().flat_map(|row| {
            let (means, scales) = (&means, &scales);
            (0..n_targets).map(move |t| (row[t] - means[t]) / scales[t])
        });
        Targets::Values { values: standardised.collect(), n_targets, means, scales }
    }

    /// A single regression target, used exactly as given.
    pub fn single(values: Vec<f64>) -> Targets {
        Targets::Values { values, n_targets: 1, means: vec![0.0], scales: vec![1.0] }
    }

    /// Classification targets from each target's class index per row
    /// (`index_of_row[target][row]`) and each target's number of classes.
    pub fn classes(index_of_row: Vec<Vec<u32>>, classes_per_target: &[usize]) -> Targets {
        if let [n_classes] = classes_per_target {
            // Invariant: one target, so one list of class indices.
            let class_of_row = index_of_row.into_iter().next().unwrap();
            return Targets::Classes { class_of_row, n_classes: *n_classes };
        }
        let n_targets = classes_per_target.len();
        // The first channel of each target: the number of classes before it.
        let first_channel: Vec<u32> = classes_per_target
            .iter()
            .scan(0, |next, &n_classes| {
                *next += n_classes as u32;
                Some(*next - n_classes as u32)
            })
            .collect();
        let n_rows = index_of_row[0].len();
        let channels = (0..n_rows)
            .flat_map(|row| (0..n_targets).map(move |t| (row, t)))
            .map(|(row, t)| first_channel[t] + index_of_row[t][row]);
        Targets::SeveralClasses { channels: channels.collect(), n_targets, n_channels: classes_per_target.iter().sum() }
    }

    pub fn n_channels(&self) -> usize {
        match self {
            Targets::Classes { n_classes, .. } => *n_classes,
            Targets::SeveralClasses { n_channels, .. } => *n_channels,
            Targets::Values { n_targets, .. } => *n_targets,
        }
    }

    /// What a [`Sample`] carries of its row's target: the class index, or
    /// the value of a single regression target. With several targets the
    /// values stay in `Targets` and are looked up by row.
    pub fn of_row(&self, row: usize) -> f64 {
        match self {
            Targets::Classes { class_of_row, .. } => class_of_row[row] as f64,
            Targets::Values { values, n_targets: 1, .. } => values[row],
            Targets::Values { .. } | Targets::SeveralClasses { .. } => 0.0,
        }
    }

    /// The channels of a row's classes, when there are several class targets.
    fn channels_of<'a>(channels: &'a [u32], n_targets: usize, sample: &Sample) -> &'a [u32] {
        &channels[sample.row as usize * n_targets..][..n_targets]
    }

    /// A row's values, when there are several regression targets.
    fn values_of<'a>(values: &'a [f64], n_targets: usize, sample: &Sample) -> &'a [f64] {
        &values[sample.row as usize * n_targets..][..n_targets]
    }

    /// Add a sample's weighted targets to the per-channel sums, when
    /// there are several targets.
    fn add_to(&self, sample: &Sample, sums: &mut [f64]) {
        match self {
            Targets::Values { values, n_targets, .. } => {
                for (sum, value) in sums.iter_mut().zip(Targets::values_of(values, *n_targets, sample)) {
                    *sum += sample.weight * value;
                }
            }
            Targets::SeveralClasses { channels, n_targets, .. } => {
                for &channel in Targets::channels_of(channels, *n_targets, sample) {
                    sums[channel as usize] += sample.weight;
                }
            }
            Targets::Classes { .. } => {}
        }
    }

    /// Whether two samples have the same target.
    pub fn same(&self, a: &Sample, b: &Sample) -> bool {
        match self {
            Targets::Classes { .. } | Targets::Values { n_targets: 1, .. } => a.target == b.target,
            Targets::Values { values, n_targets, .. } => {
                Targets::values_of(values, *n_targets, a) == Targets::values_of(values, *n_targets, b)
            }
            Targets::SeveralClasses { channels, n_targets, .. } => {
                Targets::channels_of(channels, *n_targets, a) == Targets::channels_of(channels, *n_targets, b)
            }
        }
    }

    /// Totals over a group of samples. Like [`Histogram::fill`], this
    /// runs over every sample of a node, so each kind of target has its
    /// own loop.
    pub fn totals(&self, samples: &[Sample]) -> Totals {
        fn sum_up(samples: &[Sample], n_channels: usize, add_target: impl Fn(&Sample, &mut [f64])) -> Totals {
            let mut totals = Totals::zero(n_channels);
            for sample in samples {
                totals.count += sample.count as f64;
                totals.weight += sample.weight;
                add_target(sample, &mut totals.sums);
            }
            totals
        }
        let n_channels = self.n_channels();
        match self {
            Targets::Classes { .. } => {
                sum_up(samples, n_channels, |sample, sums| sums[sample.target as usize] += sample.weight)
            }
            Targets::Values { n_targets: 1, .. } => {
                sum_up(samples, n_channels, |sample, sums| sums[0] += sample.weight * sample.target)
            }
            _ => sum_up(samples, n_channels, |sample, sums| self.add_to(sample, sums)),
        }
    }

    /// What a leaf holding these samples predicts: class probabilities,
    /// or the mean of each target in its original units (pulled towards
    /// zero when `l2` is positive).
    pub fn leaf_prediction(&self, totals: &Totals, l2: f64) -> Vec<f64> {
        let averages = totals.sums.iter().map(|sum| sum / (totals.weight + l2));
        match self {
            Targets::Classes { .. } | Targets::SeveralClasses { .. } => averages.collect(),
            Targets::Values { means, scales, .. } => {
                averages.zip(means).zip(scales).map(|((average, mean), scale)| average * scale + mean).collect()
            }
        }
    }
}

/// One training row as a tree sees it.
#[derive(Clone, Copy)]
pub struct Sample {
    /// The row's total weight: its sample weight times `count`.
    pub weight: f64,
    /// See [`Targets::of_row`].
    pub target: f64,
    /// Which row of the training data this is.
    pub row: u32,
    /// How many times the bootstrap drew the row (1 without bootstrap).
    pub count: u32,
}

/// Totals over a group of samples.
#[derive(Clone)]
pub struct Totals {
    /// Number of samples (bootstrap repeats counted).
    pub count: f64,
    /// Total sample weight.
    pub weight: f64,
    /// Weighted target sum, per channel.
    pub sums: Vec<f64>,
}

impl Totals {
    pub fn zero(n_channels: usize) -> Totals {
        Totals { count: 0.0, weight: 0.0, sums: vec![0.0; n_channels] }
    }

    /// The quality score of this group: `sum_k (S_k)^2 / (W + l2)`.
    pub fn score(&self, l2: f64) -> f64 {
        self.sums.iter().map(|sum| sum * sum).sum::<f64>() / (self.weight + l2)
    }

    /// The totals of what is left after taking `part` out of this group.
    pub fn without(&self, part: &Totals) -> Totals {
        Totals {
            count: self.count - part.count,
            weight: self.weight - part.weight,
            sums: self.sums.iter().zip(&part.sums).map(|(all, part)| all - part).collect(),
        }
    }
}

/// The best place to cut one feature.
pub struct Cut {
    /// Samples with bin code <= `bin` go left.
    pub bin: u8,
    /// Whether the samples whose value is missing go left as well. They
    /// sit in the feature's last bin, so otherwise they go right.
    pub missing_left: bool,
    /// Score of the left group plus score of the right group.
    pub score: f64,
}

/// Per-bin totals for one feature over one node's samples.
///
/// Each bin is a run of `2 + n_channels` numbers: count, weight, then the
/// per-channel sums. The histogram also notes which bins it has used, so
/// a node with few samples costs time proportional to its size, not to 256.
pub struct Histogram {
    stride: usize,
    cells: Vec<f64>,
    /// One bit per bin, set when the bin holds a sample: bin `b` is bit
    /// `b % 64` of word `b / 64`.
    occupied: [u64; MAX_BINS / 64],
}

impl Histogram {
    pub fn new(n_channels: usize) -> Histogram {
        let stride = 2 + n_channels;
        Histogram { stride, cells: vec![0.0; MAX_BINS * stride], occupied: [0; MAX_BINS / 64] }
    }

    /// Add a node's samples. `bins` holds this feature's bin code for
    /// every row of the training data. The histogram must be empty (see
    /// [`Histogram::clear`]).
    ///
    /// This is the hottest loop in the library, so each kind of target
    /// gets its own copy of it, with nothing left to decide per sample.
    pub fn fill(&mut self, bins: &[u8], samples: &[Sample], targets: &Targets) {
        match targets {
            Targets::Classes { .. } => {
                self.accumulate(bins, samples, |sample, sums| sums[sample.target as usize] += sample.weight)
            }
            Targets::Values { n_targets: 1, .. } => {
                self.accumulate(bins, samples, |sample, sums| sums[0] += sample.weight * sample.target)
            }
            _ => self.accumulate(bins, samples, |sample, sums| targets.add_to(sample, sums)),
        }
    }

    /// `add_target(sample, sums)` adds a sample's weighted target to a bin's sums.
    #[inline(always)]
    fn accumulate(&mut self, bins: &[u8], samples: &[Sample], add_target: impl Fn(&Sample, &mut [f64])) {
        for sample in samples {
            let bin = bins[sample.row as usize] as usize;
            self.occupied[bin / 64] |= 1 << (bin % 64);
            let cell = &mut self.cells[bin * self.stride..][..self.stride];
            cell[0] += sample.count as f64;
            cell[1] += sample.weight;
            add_target(sample, &mut cell[2..]);
        }
    }

    /// Fill several histograms in one pass over the samples: every
    /// sample is visited once and added to each histogram in turn,
    /// instead of visiting the samples once per feature. Each pair is
    /// one feature's histogram and its bin codes, in the same order.
    /// Every histogram must be empty (see [`Histogram::clear`]).
    ///
    /// The result is the same as filling each histogram with
    /// [`Histogram::fill`]: within one histogram, the samples are added
    /// in the same order either way, so the sums come out identical.
    pub fn fill_many(features: &mut [(&mut Histogram, &[u8])], samples: &[Sample], targets: &Targets) {
        match targets {
            Targets::Classes { .. } => {
                Self::accumulate_many(features, samples, |sample, sums| sums[sample.target as usize] += sample.weight)
            }
            Targets::Values { n_targets: 1, .. } => {
                Self::accumulate_many(features, samples, |sample, sums| sums[0] += sample.weight * sample.target)
            }
            _ => Self::accumulate_many(features, samples, |sample, sums| targets.add_to(sample, sums)),
        }
    }

    /// `add_target(sample, sums)` adds a sample's weighted target to a bin's sums.
    #[inline(always)]
    fn accumulate_many(
        features: &mut [(&mut Histogram, &[u8])],
        samples: &[Sample],
        add_target: impl Fn(&Sample, &mut [f64]),
    ) {
        for sample in samples {
            for (histogram, bins) in features.iter_mut() {
                let bin = bins[sample.row as usize] as usize;
                histogram.occupied[bin / 64] |= 1 << (bin % 64);
                let cell = &mut histogram.cells[bin * histogram.stride..][..histogram.stride];
                cell[0] += sample.count as f64;
                cell[1] += sample.weight;
                add_target(sample, &mut cell[2..]);
            }
        }
    }

    /// Take another histogram's samples out of this one. `part` must hold
    /// a subset of this histogram's samples — as a child node's samples
    /// are a subset of its parent's. What remains is the histogram of the
    /// other child, obtained without visiting a single one of its samples.
    pub fn subtract(&mut self, part: &Histogram) {
        for bin in part.occupied_bins() {
            let cell = &mut self.cells[bin * self.stride..][..self.stride];
            let part_cell = &part.cells[bin * self.stride..][..self.stride];
            // Counts are whole numbers, so this comparison is exact.
            if cell[0] == part_cell[0] {
                cell.fill(0.0);
                self.occupied[bin / 64] &= !(1 << (bin % 64));
            } else {
                for (value, part_value) in cell.iter_mut().zip(part_cell) {
                    *value -= part_value;
                }
            }
        }
    }

    /// The bins that hold at least one sample, in increasing order.
    fn occupied_bins(&self) -> impl Iterator<Item = usize> {
        let occupied = self.occupied;
        occupied.into_iter().enumerate().flat_map(|(word_index, word)| {
            let mut remaining = word;
            std::iter::from_fn(move || {
                if remaining == 0 {
                    return None;
                }
                let bit = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1; // clears the lowest set bit
                Some(word_index * 64 + bit)
            })
        })
    }

    /// How many bins hold at least one sample. One means the feature has a
    /// single value across the samples and cannot split them.
    pub fn n_occupied_bins(&self) -> usize {
        self.occupied.iter().map(|word| word.count_ones() as usize).sum()
    }

    /// Scan the bins left to right and return the best cut that leaves at
    /// least `min_samples_leaf` samples on each side and scores above
    /// `score_to_beat`.
    ///
    /// `missing_bin` is the feature's bin for missing values, if it has
    /// one. Being the last bin, its samples are on the right of every
    /// cut in the first scan. If the node holds any, a second scan tries
    /// every cut again with them on the left, and the better of the two
    /// wins (on equal scores, the first: missing to the right).
    pub fn best_cut(
        &self,
        parent: &Totals,
        min_samples_leaf: f64,
        score_to_beat: f64,
        l2: f64,
        missing_bin: Option<u8>,
    ) -> Option<Cut> {
        let n_channels = parent.sums.len();
        // Cutting after the last occupied bin would leave the right side empty.
        let n_candidates = self.n_occupied_bins().saturating_sub(1);
        let (mut best, score_to_beat) =
            self.scan(parent, min_samples_leaf, score_to_beat, l2, Totals::zero(n_channels), n_candidates, false);

        let node_has_missing = missing_bin.is_some_and(|bin| self.is_occupied(bin as usize));
        if node_has_missing {
            // Invariant: `node_has_missing` is only true for `Some` bin.
            let missing_bin = missing_bin.unwrap();
            // A cut after the node's last value bin has every value on
            // the left and only the missing rows on the right. Say so by
            // cutting after the feature's last value bin instead: for
            // this node it is the same cut, and a row that arrives later
            // with a larger value than the node has seen then goes with
            // the values, not with the missing rows.
            let last_value_bin = self.occupied_bins().nth(n_candidates.saturating_sub(1));
            if let Some(cut) = best.as_mut().filter(|cut| Some(cut.bin as usize) == last_value_bin) {
                cut.bin = missing_bin - 1;
            }
            let missing = self.cell_totals(missing_bin as usize);
            // The missing bin is the last occupied one; the last value
            // bin cannot be cut after either, with nothing left on the right.
            let n_candidates = self.n_occupied_bins().saturating_sub(2);
            let (with_missing_left, _) =
                self.scan(parent, min_samples_leaf, score_to_beat, l2, missing, n_candidates, true);
            best = with_missing_left.or(best);
        }
        best
    }

    /// Whether a bin holds at least one sample.
    fn is_occupied(&self, bin: usize) -> bool {
        self.occupied[bin / 64] & (1 << (bin % 64)) != 0
    }

    /// The totals of one bin.
    fn cell_totals(&self, bin: usize) -> Totals {
        let cell = &self.cells[bin * self.stride..][..self.stride];
        Totals { count: cell[0], weight: cell[1], sums: cell[2..].to_vec() }
    }

    /// One left-to-right scan over the first `n_candidates` occupied
    /// bins, with `left` holding what is on the left before the first
    /// bin. Returns the best cut that beats `score_to_beat`, if any, and
    /// the score the next scan has to beat.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn scan(
        &self,
        parent: &Totals,
        min_samples_leaf: f64,
        score_to_beat: f64,
        l2: f64,
        mut left: Totals,
        n_candidates: usize,
        missing_left: bool,
    ) -> (Option<Cut>, f64) {
        let mut best = None;
        let mut best_score = score_to_beat;
        for bin in self.occupied_bins().take(n_candidates) {
            let cell = &self.cells[bin * self.stride..][..self.stride];
            left.count += cell[0];
            left.weight += cell[1];
            for (sum, add) in left.sums.iter_mut().zip(&cell[2..]) {
                *sum += add;
            }

            let right_count = parent.count - left.count;
            let right_weight = parent.weight - left.weight;
            let too_few = left.count < min_samples_leaf || right_count < min_samples_leaf;
            // A side can hold samples yet (almost) no weight; it cannot be scored.
            if too_few || left.weight <= 0.0 || right_weight <= 0.0 {
                continue;
            }
            let right_squares: f64 =
                parent.sums.iter().zip(&left.sums).map(|(all, left)| (all - left) * (all - left)).sum();
            let score = left.score(l2) + right_squares / (right_weight + l2);
            if score > best_score {
                best_score = score;
                best = Some(Cut { bin: bin as u8, missing_left, score });
            }
        }
        (best, best_score)
    }

    /// Reset to empty, touching only the bins that were used.
    pub fn clear(&mut self) {
        for bin in self.occupied_bins() {
            self.cells[bin * self.stride..][..self.stride].fill(0.0);
        }
        self.occupied = [0; MAX_BINS / 64];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    /// One feature's bin code for every row, drawn at random.
    fn random_bins(n_features: usize, n_rows: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
        (0..n_features).map(|_| (0..n_rows).map(|_| rng.below(MAX_BINS) as u8).collect()).collect()
    }

    /// Most rows, in increasing order, with a random count and weight.
    /// `target_of` gives each row's target, as the targets kind needs it.
    fn random_samples(n_rows: usize, rng: &mut Rng, target_of: impl Fn(usize) -> f64) -> Vec<Sample> {
        let mut samples = Vec::new();
        for row in 0..n_rows {
            if !rng.chance(0.8) {
                continue;
            }
            samples.push(Sample {
                weight: 0.5 + rng.next_u64() as f64 / u64::MAX as f64,
                target: target_of(row),
                row: row as u32,
                count: rng.below(3) as u32 + 1,
            });
        }
        samples
    }

    /// Fill the same histograms both ways and check every cell agrees.
    fn check_fill_many(n_features: usize, targets: &Targets, samples: &[Sample], seed: u64) {
        let mut rng = Rng::new(seed, 0);
        let n_rows = samples.iter().map(|sample| sample.row as usize + 1).max().unwrap_or(0);
        let bins = random_bins(n_features, n_rows, &mut rng);

        let mut per_feature: Vec<Histogram> = (0..n_features).map(|_| Histogram::new(targets.n_channels())).collect();
        for (histogram, bins) in per_feature.iter_mut().zip(&bins) {
            histogram.fill(bins, samples, targets);
        }

        let mut one_pass: Vec<Histogram> = (0..n_features).map(|_| Histogram::new(targets.n_channels())).collect();
        let mut pairs: Vec<(&mut Histogram, &[u8])> =
            one_pass.iter_mut().zip(&bins).map(|(histogram, bins)| (histogram, bins.as_slice())).collect();
        Histogram::fill_many(&mut pairs, samples, targets);

        for (per_feature, one_pass) in per_feature.iter().zip(&one_pass) {
            assert_eq!(per_feature.cells, one_pass.cells, "every bin's totals must agree");
            assert_eq!(per_feature.occupied, one_pass.occupied, "the occupied bins must agree");
        }
    }

    #[test]
    fn one_pass_fill_matches_per_feature_fill() {
        let mut rng = Rng::new(7, 0);
        let n_rows = 500;

        // One class target.
        let class_of_row: Vec<u32> = (0..n_rows).map(|_| rng.below(3) as u32).collect();
        let targets = Targets::Classes { class_of_row: class_of_row.clone(), n_classes: 3 };
        let samples = random_samples(n_rows, &mut rng, |row| class_of_row[row] as f64);
        check_fill_many(3, &targets, &samples, 1);
        check_fill_many(60, &targets, &samples, 2);

        // One regression target.
        let values: Vec<f64> = (0..n_rows).map(|_| rng.next_u64() as f64 / u64::MAX as f64 * 10.0 - 5.0).collect();
        let targets = Targets::single(values.clone());
        let samples = random_samples(n_rows, &mut rng, |row| values[row]);
        check_fill_many(3, &targets, &samples, 3);
        check_fill_many(60, &targets, &samples, 4);

        // Several class targets.
        let index_of_row: Vec<Vec<u32>> =
            [3, 4].iter().map(|&n_classes| (0..n_rows).map(|_| rng.below(n_classes) as u32).collect()).collect();
        let targets = Targets::classes(index_of_row, &[3, 4]);
        let samples = random_samples(n_rows, &mut rng, |_| 0.0);
        check_fill_many(3, &targets, &samples, 5);
        check_fill_many(60, &targets, &samples, 6);

        // Several regression targets.
        let y = Array2::from_shape_fn((n_rows, 2), |_| rng.next_u64() as f64 / u64::MAX as f64 * 10.0 - 5.0);
        let targets = Targets::values(&y);
        let samples = random_samples(n_rows, &mut rng, |_| 0.0);
        check_fill_many(3, &targets, &samples, 7);
        check_fill_many(60, &targets, &samples, 8);
    }

    #[test]
    fn one_pass_fill_with_no_features_is_a_no_op() {
        let targets = Targets::single(vec![1.0, 2.0]);
        let samples = vec![Sample { weight: 1.0, target: 1.0, row: 0, count: 1 }];
        let mut features: Vec<(&mut Histogram, &[u8])> = Vec::new();
        Histogram::fill_many(&mut features, &samples, &targets);
    }
}
