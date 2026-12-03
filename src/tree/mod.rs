//! Decision trees: the tree itself and the code that grows one. Shared by
//! the random forest and gradient boosting.

mod binning;
mod grow;
mod histogram;

pub(crate) use binning::{BinnedFeatures, MAX_BINS};
pub(crate) use grow::{grow_tree, TreeParams, FEW_BINS, ONE_PASS_SAMPLES, ONE_PASS_THREADS, WIDE_FEATURES};
pub(crate) use histogram::Targets;

use crate::encoded::EncodedData;
use crate::error::{Error, Result};
use crate::metrics;
use ndarray::Array2;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// What a model predicts.
///
/// ```
/// use mlib::prelude::*;
///
/// let classifier = GradientBoostingSpec::default().build()?;
/// assert_eq!(classifier.spec().task, Task::Classification);
/// let regressor = GradientBoostingSpec::default().task(Task::Regression).build()?;
/// assert_eq!(regressor.spec(), GradientBoostingSpec::regressor().build()?.spec());
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Task {
    /// Predict a class. The target's distinct values are the classes.
    Classification,
    /// Predict a number.
    Regression,
}

/// A decision tree, stored as a flat node array. Node 0 is the root.
///
/// The layout is built for fast prediction: nodes are 16 bytes each, so
/// many fit in the CPU cache, and the leaves' predictions sit together in
/// one array instead of one allocation per leaf.
///
/// ```
/// use mlib::ndarray::Array2;
/// use mlib::prelude::*;
///
/// // One feature; the class is 1 from 50 upwards. One tree on all the rows.
/// let x = Array2::from_shape_fn((100, 1), |(row, _)| row as f64);
/// let y = x.mapv(|value| if value >= 50.0 { 1.0 } else { 0.0 });
/// let data = EncodedData::new(x, y)?;
/// let forest = RandomForestSpec::default().n_trees(1).bootstrap(false).build()?.fit(&data)?;
///
/// let tree = forest.tree(0);
/// assert_eq!((tree.n_nodes(), tree.n_leaves(), tree.depth()), (3, 2, 1));
///
/// // A leaf holds the probability of each class.
/// assert_eq!(tree.predict_row(&[20.0]), [1.0, 0.0]);
/// assert_eq!(tree.predict_row(&[80.0]), [0.0, 1.0]);
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "SavedTree")]
pub struct Tree {
    pub(crate) nodes: Vec<TreeNode>,
    /// Every leaf's prediction, one leaf after another, `n_outputs`
    /// numbers each: class probabilities (classification) or the mean
    /// target (regression).
    pub(crate) leaf_values: Vec<f64>,
    /// How many numbers one leaf predicts.
    pub(crate) n_outputs: usize,
    /// The category sets of the tree's categorical splits: one sorted
    /// list of codes per set — the codes that go left. A categorical
    /// node's `threshold` holds its set's index here. Empty for a
    /// tree without categorical splits, and left out of the saved
    /// form then, so a numeric tree is saved exactly as before.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) category_sets: Vec<Vec<u32>>,
    /// `category_sets` as bit masks, for the prediction walk. Not
    /// saved: derived from the sets when a tree is built or loaded.
    #[serde(skip_serializing)]
    category_masks: Vec<[u64; 4]>,
    /// Whether any split is on a set of categories. Not saved.
    #[serde(skip_serializing)]
    has_categorical_splits: bool,
    /// Whether any split sends missing values left. Most trees have no
    /// such split, and predicting with them can then skip the question.
    /// Not saved: it is read off the nodes when a model is loaded.
    #[serde(skip_serializing)]
    sends_missing_left: bool,
    /// Whether every split's children and every leaf's values lie
    /// inside the arrays. Always true for a tree this library grew;
    /// a hand-edited saved file could break it. When it holds (and
    /// the rows are wide enough), prediction may skip the bounds
    /// checks in its hot loop. Not saved: read off the nodes.
    #[serde(skip_serializing)]
    structure_is_valid: bool,
    /// The largest feature index any split looks at. Not saved.
    #[serde(skip_serializing)]
    max_feature: usize,
}

/// A tree as it is read from a saved model.
#[derive(Deserialize)]
struct SavedTree {
    nodes: Vec<TreeNode>,
    leaf_values: Vec<f64>,
    n_outputs: usize,
    /// The category sets of the categorical splits. Absent in a file
    /// saved before categorical splits existed: a purely numeric tree.
    #[serde(default)]
    category_sets: Vec<Vec<u32>>,
}

impl From<SavedTree> for Tree {
    fn from(saved: SavedTree) -> Tree {
        Tree::new(saved.nodes, saved.leaf_values, saved.n_outputs, saved.category_sets)
    }
}

/// One node of a tree, as [`Tree::node`] describes it.
///
/// ```
/// use mlib::ndarray::Array2;
/// use mlib::prelude::*;
///
/// // One feature; the class is 1 from 50 upwards. One tree on all the rows.
/// let x = Array2::from_shape_fn((100, 1), |(row, _)| row as f64);
/// let y = x.mapv(|value| if value >= 50.0 { 1.0 } else { 0.0 });
/// let data = EncodedData::new(x, y)?;
/// let forest = RandomForestSpec::default().n_trees(1).bootstrap(false).build()?.fit(&data)?;
/// let tree = forest.tree(0);
///
/// // The root asks one question and sends the row left or right.
/// let Node::Split { feature, threshold, left, right } = tree.node(0) else {
///     panic!("the root of this tree is a split");
/// };
/// assert_eq!(feature, 0);
/// assert!((49.0..50.0).contains(&threshold));
/// assert_eq!(tree.node(left), Node::Leaf { prediction: &[1.0, 0.0] });
/// assert_eq!(tree.node(right), Node::Leaf { prediction: &[0.0, 1.0] });
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Node<'a> {
    /// Rows whose `feature` value is at most `threshold` continue at node
    /// `left`; the rest continue at node `right`. A row whose value is
    /// missing goes right, unless [`Tree::missing_goes_left`] says
    /// otherwise for this node.
    Split {
        /// Which feature is looked at, by its position among the model's features.
        feature: usize,
        /// The value the feature is compared with.
        threshold: f64,
        /// The node for rows at or below the threshold.
        left: usize,
        /// The node for rows above it.
        right: usize,
    },
    /// Rows whose `feature` value is one of `categories` — category
    /// codes, in increasing order — continue at node `left`; the rest
    /// continue at node `right`. A row whose value is missing goes
    /// right, unless [`Tree::missing_goes_left`] says otherwise for
    /// this node. The names behind the codes are in the fitted
    /// model's features (see
    /// [`FeatureKind::Categorical`](crate::FeatureKind::Categorical)).
    CategorySplit {
        /// Which feature is looked at, by its position among the model's features.
        feature: usize,
        /// The category codes that go left, in increasing order.
        categories: &'a [u32],
        /// The node for rows in one of the categories.
        left: usize,
        /// The node for rows in any other category.
        right: usize,
    },
    /// The end of a path: class probabilities (classification) or the
    /// mean of each target (regression).
    Leaf {
        /// One number per class, or one per regression target.
        prediction: &'a [f64],
    },
}

/// Marks a leaf in `TreeNode::feature`.
const LEAF: u32 = u32::MAX;

/// The bit of `TreeNode::feature` that says "missing values go left".
const MISSING_LEFT: u32 = 1 << 31;

/// The bit of `TreeNode::feature` that says "this split is on a set of
/// categories" (see `Tree::category_sets`).
const CATEGORICAL: u32 = 1 << 30;

/// The bits of `TreeNode::feature` that hold the feature index.
const FEATURE_INDEX: u32 = !(MISSING_LEFT | CATEGORICAL);

/// How a node is stored. Kept small (16 bytes) because prediction speed
/// depends on how many nodes fit in the CPU cache; [`Node`] is the
/// readable form, and [`SavedNode`] the form written to a file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "SavedNode", into = "SavedNode")]
pub(crate) struct TreeNode {
    /// Rows with `value <= threshold` go left, the rest go right.
    /// For a categorical split there is no threshold to compare with,
    /// so this holds the index of the node's category set in
    /// `Tree::category_sets`, as an exact whole number — a pun, kept
    /// so that every numeric tree's nodes stay what they were.
    threshold: f64,
    /// Feature index to split on, or `LEAF`. A split node's highest
    /// bits are `MISSING_LEFT` and `CATEGORICAL`: there was no room
    /// for them anywhere else.
    feature: u32,
    /// Split node: the index of the left child. The right child is always
    /// the node after it.
    /// Leaf: which leaf this is, counting from 0 — its position in
    /// `Tree::leaf_values`.
    left_or_leaf: u32,
}

/// A node as it is written to a saved model: the same numbers, with
/// "missing values go left" spelled out. It is left out when false, so a
/// tree without such nodes is saved exactly as before they existed.
#[derive(Serialize, Deserialize)]
struct SavedNode {
    threshold: f64,
    feature: u32,
    left_or_leaf: u32,
    #[serde(default, skip_serializing_if = "is_false")]
    missing_left: bool,
}

fn is_false(flag: &bool) -> bool {
    !flag
}

impl From<SavedNode> for TreeNode {
    fn from(saved: SavedNode) -> TreeNode {
        let flag = if saved.missing_left && saved.feature != LEAF { MISSING_LEFT } else { 0 };
        TreeNode { threshold: saved.threshold, feature: saved.feature | flag, left_or_leaf: saved.left_or_leaf }
    }
}

impl From<TreeNode> for SavedNode {
    fn from(node: TreeNode) -> SavedNode {
        let feature = if node.is_leaf() { LEAF } else { node.feature & !MISSING_LEFT };
        SavedNode {
            threshold: node.threshold,
            feature,
            left_or_leaf: node.left_or_leaf,
            missing_left: node.missing_goes_left(),
        }
    }
}

impl TreeNode {
    /// A leaf: number `leaf_number` among the tree's leaves.
    pub(crate) fn leaf(leaf_number: usize) -> TreeNode {
        TreeNode { threshold: 0.0, feature: LEAF, left_or_leaf: leaf_number as u32 }
    }

    /// A split on `feature` whose children are nodes `left` and `left + 1`.
    pub(crate) fn split(feature: usize, threshold: f64, left: usize, missing_left: bool) -> TreeNode {
        let flag = if missing_left { MISSING_LEFT } else { 0 };
        TreeNode { threshold, feature: feature as u32 | flag, left_or_leaf: left as u32 }
    }

    /// A split on the categories of `feature` whose codes are in
    /// `Tree::category_sets[set_index]`; children are nodes `left`
    /// and `left + 1`.
    pub(crate) fn category_split(feature: usize, set_index: usize, left: usize, missing_left: bool) -> TreeNode {
        let flag = CATEGORICAL | if missing_left { MISSING_LEFT } else { 0 };
        TreeNode { threshold: set_index as f64, feature: feature as u32 | flag, left_or_leaf: left as u32 }
    }

    pub(crate) fn is_leaf(&self) -> bool {
        self.feature == LEAF
    }

    /// Whether this node splits on a set of categories.
    fn is_categorical(&self) -> bool {
        !self.is_leaf() && self.feature & CATEGORICAL != 0
    }

    /// The feature this node splits on.
    fn feature_index(&self) -> usize {
        (self.feature & FEATURE_INDEX) as usize
    }

    /// Whether a split node sends rows with a missing value left.
    fn missing_goes_left(&self) -> bool {
        !self.is_leaf() && self.feature & MISSING_LEFT != 0
    }

    /// The index of the child a row of features moves to.
    #[inline]
    fn child_for(&self, row: &[f64]) -> usize {
        let value = row[self.feature_index()];
        // A missing value (NaN) is not `<=` anything, so by itself it goes right.
        let goes_left = (value <= self.threshold) | (value.is_nan() & (self.feature & MISSING_LEFT != 0));
        self.left_or_leaf as usize + if goes_left { 0 } else { 1 }
    }

    /// The same, for a tree in which no split sends missing values left:
    /// a missing value goes right by itself, and there is nothing to look up.
    #[inline]
    fn child_for_missing_right(&self, row: &[f64]) -> usize {
        let goes_left = row[self.feature_index()] <= self.threshold;
        self.left_or_leaf as usize + if goes_left { 0 } else { 1 }
    }

    /// `child_for` without the bounds check on the row.
    ///
    /// # Safety
    /// The row must hold a value at this node's feature index.
    #[inline]
    unsafe fn child_for_unchecked(&self, row: &[f64]) -> usize {
        // SAFETY: the caller guarantees the feature index is in range.
        let value = unsafe { *row.get_unchecked(self.feature_index()) };
        let goes_left = (value <= self.threshold) | (value.is_nan() & (self.feature & MISSING_LEFT != 0));
        self.left_or_leaf as usize + if goes_left { 0 } else { 1 }
    }

    /// `child_for_missing_right` without the bounds check on the row.
    ///
    /// # Safety
    /// The row must hold a value at this node's feature index.
    #[inline]
    unsafe fn child_for_missing_right_unchecked(&self, row: &[f64]) -> usize {
        // SAFETY: the caller guarantees the feature index is in range.
        let goes_left = unsafe { *row.get_unchecked(self.feature_index()) } <= self.threshold;
        self.left_or_leaf as usize + if goes_left { 0 } else { 1 }
    }
}

/// How many rows walk down a tree side by side (see `add_predictions`).
const ROWS_IN_STEP: usize = 8;

/// How many trees are walked over the rows together (see
/// `sum_tree_predictions`).
const TREES_IN_CHUNK: usize = 10;

impl Tree {
    /// A tree from its nodes, its leaves' predictions, and the
    /// category sets its categorical splits refer to.
    pub(crate) fn new(
        nodes: Vec<TreeNode>,
        leaf_values: Vec<f64>,
        n_outputs: usize,
        mut category_sets: Vec<Vec<u32>>,
    ) -> Tree {
        // Sets are stored sorted, without repeats — the shape the
        // checked walk's binary search and the masks both expect. A
        // tree this library grew already has them so; a hand-edited
        // saved file might not.
        for set in &mut category_sets {
            set.sort_unstable();
            set.dedup();
        }
        let category_masks: Vec<[u64; 4]> = category_sets
            .iter()
            .map(|set| {
                let mut mask = [0u64; 4];
                for &code in set {
                    if code < 256 {
                        mask[code as usize / 64] |= 1 << (code % 64);
                    }
                }
                mask
            })
            .collect();
        let sends_missing_left = nodes.iter().any(TreeNode::missing_goes_left);
        let has_categorical_splits = nodes.iter().any(TreeNode::is_categorical);
        // Read off the nodes once, so prediction can skip its bounds
        // checks when the tree is well formed (see `add_predictions`).
        let mut structure_is_valid = !nodes.is_empty();
        let mut max_feature = 0;
        for node in &nodes {
            if node.is_leaf() {
                let end =
                    (node.left_or_leaf as usize).checked_mul(n_outputs).and_then(|start| start.checked_add(n_outputs));
                structure_is_valid &= end.is_some_and(|end| end <= leaf_values.len());
            } else {
                structure_is_valid &= node.left_or_leaf as usize + 1 < nodes.len();
                max_feature = max_feature.max(node.feature_index());
                if node.is_categorical() {
                    // The set index (in `threshold`) must name a set,
                    // and every code in it must be a code.
                    let set = node.threshold;
                    let set_ok = set >= 0.0
                        && set == set.trunc()
                        && category_sets.get(set as usize).is_some_and(|codes| codes.iter().all(|&code| code < 256));
                    structure_is_valid &= set_ok;
                }
            }
        }
        Tree {
            nodes,
            leaf_values,
            n_outputs,
            category_sets,
            category_masks,
            has_categorical_splits,
            sends_missing_left,
            structure_is_valid,
            max_feature,
        }
    }

    /// How many nodes the tree has, splits and leaves together.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// How many leaves the tree has.
    pub fn n_leaves(&self) -> usize {
        self.leaf_values.len() / self.n_outputs
    }

    /// The number of splits on the longest path from the root to a leaf.
    /// A tree that is a single leaf has depth 0.
    pub fn depth(&self) -> usize {
        let mut deepest = 0;
        let mut to_visit = vec![(0, 0)];
        while let Some((index, depth)) = to_visit.pop() {
            deepest = deepest.max(depth);
            match self.node(index) {
                Node::Split { left, right, .. } | Node::CategorySplit { left, right, .. } => {
                    to_visit.extend([(left, depth + 1), (right, depth + 1)]);
                }
                Node::Leaf { .. } => {}
            }
        }
        deepest
    }

    /// Node number `index`, in readable form. Node 0 is the root. Panics
    /// if there is no such node.
    pub fn node(&self, index: usize) -> Node<'_> {
        let node = &self.nodes[index];
        if node.is_leaf() {
            return Node::Leaf { prediction: self.leaf_prediction(node) };
        }
        let left = node.left_or_leaf as usize;
        if node.is_categorical() {
            return Node::CategorySplit {
                feature: node.feature_index(),
                categories: &self.category_sets[node.threshold as usize],
                left,
                right: left + 1,
            };
        }
        Node::Split { feature: node.feature_index(), threshold: node.threshold, left, right: left + 1 }
    }

    /// Whether node number `index` sends a row left when its value for
    /// the node's feature is missing. A split learns this from the
    /// training rows: missing values go to the side where they fit best.
    /// False for a leaf, and for a split whose training rows had nothing
    /// missing — there a missing value goes right, with the large values.
    /// Panics if there is no such node.
    ///
    /// ```
    /// use mlib::ndarray::Array2;
    /// use mlib::prelude::*;
    ///
    /// // The feature is missing in every third row, and those rows are
    /// // like the low values: their class is 0, as it is below 50.
    /// let x = Array2::from_shape_fn((99, 1), |(row, _)| if row % 3 == 0 { f64::NAN } else { row as f64 });
    /// let y = x.mapv(|value| if value >= 50.0 { 1.0 } else { 0.0 });
    /// let data = EncodedData::new(x, y)?;
    /// let forest = RandomForestSpec::default().n_trees(1).bootstrap(false).build()?.fit(&data)?;
    ///
    /// // One split is enough: low and missing to the left, high to the right.
    /// let tree = forest.tree(0);
    /// assert_eq!(tree.n_nodes(), 3);
    /// assert!(tree.missing_goes_left(0));
    /// assert_eq!(tree.predict_row(&[f64::NAN]), [1.0, 0.0]); // class 0
    /// assert_eq!(tree.predict_row(&[80.0]), [0.0, 1.0]); // class 1
    /// # Ok::<(), Error>(())
    /// ```
    pub fn missing_goes_left(&self, index: usize) -> bool {
        self.nodes[index].missing_goes_left()
    }

    /// The prediction stored in a leaf node.
    pub(crate) fn leaf_prediction(&self, leaf: &TreeNode) -> &[f64] {
        &self.leaf_values[leaf.left_or_leaf as usize * self.n_outputs..][..self.n_outputs]
    }

    /// Walk one row of features down to its leaf and return the leaf's prediction.
    pub fn predict_row(&self, row: &[f64]) -> &[f64] {
        let mut node = &self.nodes[0];
        while !node.is_leaf() {
            node = &self.nodes[self.child_for_checked(node, row)];
        }
        self.leaf_prediction(node)
    }

    /// The child a row moves to, with every lookup checked: what
    /// `predict_row` uses, since it takes an arbitrary caller slice.
    fn child_for_checked(&self, node: &TreeNode, row: &[f64]) -> usize {
        if node.is_categorical() {
            self.child_for_categorical::<false, true>(node, row)
        } else {
            node.child_for(row)
        }
    }

    /// The child a row moves to at a categorical split: left when
    /// the row's code is in the node's category set, or when its
    /// value is missing and the node sends missing values left.
    ///
    /// With `UNCHECKED`, the row and mask lookups skip their bounds
    /// checks; the caller must then guarantee the tree is well
    /// formed (see `add_predictions`) and the row holds the node's
    /// feature. Without it, membership is a binary search over the
    /// stored codes, safe for any set index a hand-edited saved
    /// file holds. With `MISSING_LEFT` false no split in the tree
    /// sends missing values left, so a missing value goes right
    /// without the node's flag being read.
    #[inline]
    fn child_for_categorical<const UNCHECKED: bool, const MISSING_LEFT: bool>(
        &self,
        node: &TreeNode,
        row: &[f64],
    ) -> usize {
        let value = if UNCHECKED {
            // SAFETY: guaranteed by the caller (see above).
            unsafe { *row.get_unchecked(node.feature_index()) }
        } else {
            row[node.feature_index()]
        };
        // A code is a whole number in [0, 256); anything else that is
        // not missing — a hand-built row with a stray value — goes right.
        let is_code = (0.0..256.0).contains(&value) && value == value.trunc();
        let goes_left = if value.is_nan() {
            MISSING_LEFT && node.missing_goes_left()
        } else if UNCHECKED {
            // SAFETY: guaranteed by the caller — `Tree::new` checked
            // that the set index (in `threshold`) names a set.
            let mask = unsafe { self.category_masks.get_unchecked(node.threshold as usize) };
            is_code && mask[value as usize / 64] >> (value as usize % 64) & 1 == 1
        } else {
            is_code
                && self
                    .category_sets
                    .get(node.threshold as usize)
                    .is_some_and(|codes| codes.binary_search(&(value as u32)).is_ok())
        };
        node.left_or_leaf as usize + if goes_left { 0 } else { 1 }
    }

    /// Add this tree's prediction for every row to `totals`.
    ///
    /// `rows` holds the feature values row after row (`n_features` each);
    /// `totals` holds `n_outputs` numbers per row.
    ///
    /// The result is the same as calling `predict_row` on each row, but
    /// several rows walk down the tree side by side, one level at a time.
    /// Each step of a walk waits on memory for the next node; with several
    /// walks in flight the CPU fetches their nodes at the same time instead
    /// of one after another, which makes prediction two to three times faster.
    pub(crate) fn add_predictions(&self, rows: &[f64], n_features: usize, totals: &mut [f64]) {
        // When the tree is well formed (checked once, when it was
        // built) and the rows hold every feature it splits on, the
        // walk may skip its bounds checks: every position it visits
        // and every feature it reads is then known to be in range.
        // Anything else takes the checked walk, exactly as before.
        let unchecked = self.structure_is_valid && self.max_feature < n_features;
        match (self.has_categorical_splits, self.sends_missing_left, unchecked) {
            (true, true, true) => self.walk::<true, true, true>(rows, n_features, totals),
            (true, true, false) => self.walk::<false, true, true>(rows, n_features, totals),
            (true, false, true) => self.walk::<true, false, true>(rows, n_features, totals),
            (true, false, false) => self.walk::<false, false, true>(rows, n_features, totals),
            (false, true, true) => self.walk::<true, true, false>(rows, n_features, totals),
            (false, true, false) => self.walk::<false, true, false>(rows, n_features, totals),
            (false, false, true) => self.walk::<true, false, false>(rows, n_features, totals),
            (false, false, false) => self.walk::<false, false, false>(rows, n_features, totals),
        }
    }

    /// `add_predictions`, with the choices that shape the hot loop
    /// fixed at compile time, so each combination gets its own copy of
    /// the loop. With `UNCHECKED`, the node and feature lookups skip
    /// their bounds checks; the caller must then guarantee the tree
    /// is well formed and the rows hold every feature it splits on
    /// (see `add_predictions`). With `CATEGORICAL`, a split on a set
    /// of categories tests the row's code against the set; without
    /// it, the loop is the plain numeric one, with no new branch.
    #[inline(always)]
    fn walk<const UNCHECKED: bool, const MISSING_LEFT: bool, const CATEGORICAL: bool>(
        &self,
        rows: &[f64],
        n_features: usize,
        totals: &mut [f64],
    ) {
        let row_groups = rows.chunks(n_features * ROWS_IN_STEP);
        let total_groups = totals.chunks_mut(self.n_outputs * ROWS_IN_STEP);
        for (rows, totals) in row_groups.zip(total_groups) {
            // Where each row's walk currently is. All start at the root.
            let mut position = [0; ROWS_IN_STEP];
            let mut any_moved = true;
            while any_moved {
                any_moved = false;
                for (position, row) in position.iter_mut().zip(rows.chunks(n_features)) {
                    let node = if UNCHECKED {
                        // SAFETY: guaranteed by the caller (see above).
                        unsafe { self.nodes.get_unchecked(*position) }
                    } else {
                        &self.nodes[*position]
                    };
                    if !node.is_leaf() {
                        *position = if CATEGORICAL && node.is_categorical() {
                            self.child_for_categorical::<UNCHECKED, MISSING_LEFT>(node, row)
                        } else if MISSING_LEFT {
                            if UNCHECKED {
                                // SAFETY: guaranteed by the caller (see above).
                                unsafe { node.child_for_unchecked(row) }
                            } else {
                                node.child_for(row)
                            }
                        } else if UNCHECKED {
                            // SAFETY: guaranteed by the caller (see above).
                            unsafe { node.child_for_missing_right_unchecked(row) }
                        } else {
                            node.child_for_missing_right(row)
                        };
                        any_moved = true;
                    }
                }
            }
            for (position, row_totals) in position.iter().zip(totals.chunks_mut(self.n_outputs)) {
                let prediction = self.leaf_prediction(&self.nodes[*position]);
                for (total, value) in row_totals.iter_mut().zip(prediction) {
                    *total += value;
                }
            }
        }
    }
}

/// For every row of `x`, the sum of the trees' predictions: one flat run
/// of `n_outputs` numbers per row.
pub(crate) fn sum_tree_predictions(trees: &[Tree], x: &Array2<f64>) -> Vec<f64> {
    let (n_features, n_outputs) = (x.ncols(), trees[0].n_outputs);
    let x = x.as_standard_layout();
    // Invariant: a standard-layout array is one contiguous row-major slice.
    let values = x.as_slice().unwrap();

    // Rows are handled in blocks, in parallel, and the trees in
    // chunks: within a chunk each block's totals stay in cache across
    // its trees, and every thread walks the same trees at the same
    // time, so their nodes are loaded once between them. Blocks are
    // large enough for that to pay off, and small enough to keep
    // every core busy.
    let block_rows = (x.nrows() / (2 * rayon::current_num_threads())).clamp(256, 16_384);
    let mut totals = vec![0.0; values.len() / n_features * n_outputs];
    for tree_chunk in trees.chunks(TREES_IN_CHUNK) {
        values.par_chunks(n_features * block_rows).zip(totals.par_chunks_mut(n_outputs * block_rows)).for_each(
            |(block, block_totals)| {
                for tree in tree_chunk {
                    tree.add_predictions(block, n_features, block_totals);
                }
            },
        );
    }
    totals
}

/// Reject data a model cannot learn from. Tree models take missing
/// values in `x` (NaN); the linear model does not.
pub(crate) fn check_training_data(data: &EncodedData, missing_allowed: bool) -> Result<()> {
    let n_rows = data.num_rows();
    if n_rows == 0 || data.num_features() == 0 {
        return Err(Error::shape(
            "at least one row and one feature",
            format!("{n_rows} rows × {} features", data.num_features()),
        ));
    }
    if data.y.nrows() != n_rows || data.y.ncols() == 0 {
        return Err(Error::shape(
            format!("y with {n_rows} rows and at least one target"),
            format!("{} rows × {} targets", data.y.nrows(), data.y.ncols()),
        ));
    }
    if data.y.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidData("y must not contain NaN or infinite values".to_string()));
    }
    if data.x.iter().any(|value| value.is_infinite()) {
        return Err(Error::InvalidData("x must not contain infinite values".to_string()));
    }
    if !missing_allowed && data.x.iter().any(|value| value.is_nan()) {
        return Err(Error::InvalidData(
            "x has missing values (NaN), which this model cannot use — add an Imputer or drop the rows".to_string(),
        ));
    }
    if let Some(weights) = &data.weights {
        if weights.len() != n_rows {
            return Err(Error::shape(format!("{n_rows} weights"), format!("{}", weights.len())));
        }
        let usable = weights.iter().all(|w| w.is_finite() && *w >= 0.0) && weights.iter().any(|w| *w > 0.0);
        if !usable {
            return Err(Error::InvalidData(
                "sample weights must be finite, non-negative, and not all zero".to_string(),
            ));
        }
    }
    Ok(())
}

/// Check the categorical features of training data against the
/// spec's category limit, and report how many categories each
/// feature has (`None` for a numeric feature) — the counts the
/// binning and the split search need.
///
/// A categorical feature's values must be codes: whole numbers from
/// 0 up to its category count, or NaN for missing. Its categories,
/// plus one bin for missing values when there are any, must fit in
/// the 256 bins.
pub(crate) fn categorical_counts(data: &EncodedData, max_categories: usize) -> Result<Vec<Option<usize>>> {
    let mut counts = Vec::with_capacity(data.num_features());
    for (j, feature) in data.features.iter().enumerate() {
        let Some(categories) = feature.categories() else {
            counts.push(None);
            continue;
        };
        let n_categories = categories.len();
        if n_categories > max_categories {
            return Err(Error::InvalidData(format!(
                "feature '{}' has {n_categories} categories, more than max_categories ({max_categories}) — raise the limit (up to 256) or encode the column (TargetOrderedEncoder is built for many categories)",
                feature.display_name()
            )));
        }
        let column = data.x.column(j);
        let has_missing = column.iter().any(|value| value.is_nan());
        if n_categories + has_missing as usize > MAX_BINS {
            return Err(Error::InvalidData(format!(
                "feature '{}' has {n_categories} categories and missing values, which needs {} bins but at most {MAX_BINS} fit — encode the column instead (TargetOrderedEncoder is built for many categories)",
                feature.display_name(),
                n_categories + 1
            )));
        }
        for &value in column.iter() {
            let is_code = value.is_nan() || (value >= 0.0 && value < n_categories as f64 && value == value.trunc());
            if !is_code {
                return Err(Error::InvalidData(format!(
                    "feature '{}' holds category codes, but a value is {value}, not a whole-number code below {n_categories} (or NaN for missing)",
                    feature.display_name()
                )));
            }
        }
        counts.push(Some(n_categories));
    }
    Ok(counts)
}

/// A model's default score. Classification: accuracy. Regression: R²,
/// averaged over the targets when there are several.
pub(crate) fn default_score(task: Task, y_true: &Array2<f64>, y_pred: &Array2<f64>) -> Result<f64> {
    let metric = match task {
        Task::Classification => metrics::accuracy,
        Task::Regression => metrics::r2_score,
    };
    metrics::mean_over_targets(metric, y_true, y_pred)
}

/// Check that data to predict on has the features the model was fitted on.
pub(crate) fn check_n_features(data: &EncodedData, n_features: usize) -> Result<()> {
    if data.num_features() != n_features {
        return Err(Error::shape(format!("{n_features} features"), format!("{}", data.num_features())));
    }
    Ok(())
}

/// Rescale gains to shares that sum to 1 (all zeros stay zeros).
pub(crate) fn as_shares(mut gains: Vec<f64>) -> Vec<f64> {
    let total: f64 = gains.iter().sum();
    if total > 0.0 {
        gains.iter_mut().for_each(|gain| *gain /= total);
    }
    gains
}

/// Add up several lists of per-feature numbers, feature by feature.
pub(crate) fn sum_per_feature<'a>(lists: impl IntoIterator<Item = &'a Vec<f64>>, n_features: usize) -> Vec<f64> {
    let mut totals = vec![0.0; n_features];
    for list in lists {
        for (total, value) in totals.iter_mut().zip(list) {
            *total += value;
        }
    }
    totals
}
