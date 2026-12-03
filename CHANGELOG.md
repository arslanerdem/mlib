# Changelog

What changed in each release, written for someone using the library.
The record starts at 0.1.0; versions 0.0.1 to 0.0.3 were early
snapshots published while the design settled.

## 0.2.0 — 2026-12-03

- **The trees split on categories directly.** A `Categorical`
  column can now go into a random forest or gradient boosting
  with no encoder in front of it: each split tests whether a
  row's category is in a chosen set, and the search finds the
  best set exactly (for regression and two-class targets, which
  covers every boosting tree). A category never seen in training
  is treated as a missing value, and the same categories in a
  different dictionary order predict the same. Two settings come
  with it: `max_categories` (default 256) caps how many
  categories a column may have before the fit refuses and points
  at the encoders, and `Node` gained a `CategorySplit` variant
  for reading a fitted tree node by node. A forest with several
  classes or several targets orders the categories once per class
  (or target) and takes the best split over those orderings.
  Saved models move to
  format version 2: every 0.1.x file still loads and predicts
  the same, and 0.1.x releases refuse the new files rather than
  misread them.
- **Boosting can grow one tree per target instead of one per
  class.** The new `multi_output_trees` setting on
  `GradientBoostingSpec` (off by default) makes each round grow a
  single tree whose leaves hold a correction for every class of
  the target at once. On a many-class problem a round is then one
  tree instead of one per class — faster to fit, though the
  splits must serve every class at once, so more rounds may be
  needed for the same quality. With the setting off, fits are
  bit-identical to before. A model fitted with it stores its
  trees per target; `tree(score, round)` panics for such a model
  (there is no tree for one score) — `trees()` reads them.

## 0.1.5 — 2026-12-01

- **Wide-data boosting is faster on many-core machines.** When a
  node's features are mostly low-cardinality, the tree builder can
  fill every feature's histogram in one pass over the rows instead
  of one feature at a time. That pays on a machine with a core or
  two, but with many cores filling one feature at a time — in
  parallel — is faster, and the automatic choice was taking the
  one pass anyway (up to about a fifth slower on wide data in the
  worst case measured). The one pass is now taken only when the
  fit runs on at most two threads. Same models, bit for bit; only
  the fit time changes.

## 0.1.4 — 2026-11-30

- **The forest can skip features that cannot split.** The new
  `skip_constant_features` setting on `RandomForestSpec` (off by
  default) makes each split's random feature draw skip the
  features that are constant across the node's rows — drawing one
  wastes the draw, since it cannot split the node. On data with
  many binary or one-hot features most draws are wasted that way
  deep in a tree; with the setting on, every draw lands on a
  feature that can split. On Covertype that is worth about 1.5
  points of accuracy (0.968 against 0.953, scikit-learn 0.956) at
  about a sixth more fit time, and the trees come out half the
  size; on continuous data it changes nothing. Off is the old
  forest exactly.
- **Prediction does less work.** Trees are now walked over the
  rows in chunks, so each block of rows keeps its running totals
  in cache across several trees while every core walks the same
  trees at the same time, and a tree whose structure has been
  checked once (when it was fitted or loaded) is walked without
  bounds checks in the inner loop. Same predictions, bit for
  bit; about 7% less CPU time single-threaded on Covertype
  (about 4% across four cores on the test machine). Boosting
  shares the path and gets the same gain.

## 0.1.3 — 2026-11-28

- **A target-ordered encoder for categories.** `TargetOrderedEncoder`
  replaces each category with its rank in target rate — lowest rate
  first — so one threshold split on the rank separates the low-rate
  categories from the high-rate ones. For a binary target or a
  regression target, that is the grouping a native categorical split
  would express, without fragmenting the data across one-category-at-a
  -time splits the way one-hot encoding does. A rare category's rate
  is shrunk toward the overall rate (smoothing 10 by default), and a
  category the encoder has not seen, or a missing value, encodes as
  missing for the tree models' missing-value path.
- **No leakage from it.** The training rows are encoded out-of-fold:
  each row's rank comes from the other folds' targets, never its own.
  New rows are ranked by all the training data. Cross-validation
  encodes each fold from its training rows only, as it refits every
  step per fold.
- Binary classification and regression only, with one target: a
  multi-class target is refused, since the mean of class labels is
  meaningless. (Native categorical splits inside the trees are still
  planned for 0.2.0.)
- **The California housing data is now the full dataset.**
  `tests/data/california_housing.csv` holds all 20,640 districts
  instead of a 10,000-row sample, so the housing example and the tests
  run on the same data the speed table quotes. The CSV in the package
  grows from 570 KB to 1.2 MB.
- **Boosting fits faster on wide, low-cardinality data.** Once a node
  has at least 32 features to examine, those features average at most
  64 bins, and the node has at least 150,000 samples, its histograms
  are filled in one pass over the rows instead of visiting the rows
  once per feature. On Covertype-like data the boosting fit is about
  5% faster (up to 10% when the features are all binary); on narrow,
  continuous, or small data nothing changes. The models are
  identical — same splits, same predictions, same saved bytes.
- **The linear model can drop features.** `LinearModelSpec` takes an
  `l1_regularization` penalty alongside the existing L2 one (set
  both for an elastic net). Where L2 only shrinks coefficients, L1
  sets the unhelpful ones to exactly 0, so the fitted model names
  the features it actually uses. It works for regression and
  classification, with several targets, class weights, and sample
  weights; with no L1 penalty the model is exactly what it was
  before. Against scikit-learn after a `StandardScaler`:
  `Lasso(alpha)` is `l1_regularization = alpha * n_rows`, and
  `LogisticRegression(C, l1_ratio = 1)` is
  `l1_regularization = 1 / C`.
- **Permutation importance.** `permutation_importance` measures how
  much each feature matters to a fitted model by shuffling it and
  watching the score drop: a feature the model leans on drops the
  score a lot, one it ignores drops it by about nothing. Through a
  pipeline (`permutation_importance_pipeline`) the features are the
  input columns — a one-hot encoded column is shuffled as one
  feature, before encoding — while on encoded data each column,
  dummies included, is shuffled on its own. Either can be scored by
  the model's own score or by any named scorer
  (`_with_scorer` variants). The same seed always gives the same
  answer, and asking for more repeats keeps the earlier ones.
- **Class weights work with several class targets.** They used to be
  refused. Now `Balanced` balances each target by its own class
  counts, a `PerClass` map applies to every target that has the named
  class, and the new `ClassWeight::PerTarget` gives each target a
  choice of its own — balance one target, weight another by hand,
  leave a third alone. Boosting and the linear model fit each
  target's scores with that target's weights; the forest, whose trees
  predict every target at once, weighs a row by the product of its
  class weights across the targets, as scikit-learn's forest does.
  Single-target fits are unchanged, to the last bit.
- New for your own code: `Transformer::fit_with_targets` and
  `fit_transform_with_targets`, with defaults that ignore the targets
  — a pipeline fits its steps that way, so a step of your own that
  learns from the target sees it; `ModelData::y_table`;
  `check_supervised_transformer`, the conformance battery for such a
  step. Saved models from earlier releases load and predict as
  before.

## 0.1.2 — 2026-11-19

- **The forest and gradient boosting learn from missing values.** No
  imputing is needed: leave the missing values in, and every split
  works out which side they belong on — or separates "has a value"
  from "is missing" when that is what matters. On California housing
  with holes in three columns, this scores higher than filling them
  with the median (boosting R² 0.632 against 0.619), as it does in
  scikit-learn.
- **One behaviour changed.** A pipeline ending in a forest or boosting
  that left a missing number unfilled used to stop with an error; it
  now fits. Put an `Imputer` in if you want the old result. The linear
  model still needs complete data and says so.
- Nothing changes for complete data: the same model, byte for byte, at
  the same speed. Saved models from 0.1.0 and 0.1.1 load and predict as
  before.
- New for your own code: `Tree::missing_goes_left` to read where a
  split sends missing values; `Estimator::accepts_missing` (default
  false) for a model of your own that handles them;
  `EncodedData::from_table_with_missing`.
- `check_estimator` no longer demands that a model reject a missing
  value if the model says it accepts them.
- The quick-start in the README and the crate documentation now builds
  its table from data in the example itself, so it runs as written;
  the crate-docs copy is run as a test.

## 0.1.1 — 2026-11-15

Additions only: code written against 0.1.0 compiles unchanged, files
saved by 0.1.0 load and predict the same, and a model fitted with the
settings of 0.1.0 comes out byte for byte the same.

- **More metrics**: `precision_score`, `recall_score` and
  `roc_auc_score` for two classes; `f1_macro`, `f1_weighted` and
  `balanced_accuracy_score` for any number. All are scorers too:
  "precision", "recall", "roc_auc", "f1_macro", "f1_weighted",
  "balanced_accuracy", and "roc_auc_ovr" for more than two classes.
- **Probability scorers work on any classifier.** "log_loss" (and the
  two ROC scorers) used to need one target with classes labelled 0 and
  1. They now take any number of classes, any labels and several
  targets. Your own `Scorer` can do the same through the new
  `score_probabilities` method; one written for 0.1.0 works as before.
- **Class weights**: `.class_weight(ClassWeight::Balanced)` on any of
  the three models makes a rare class count as much as a common one, as
  in scikit-learn; `ClassWeight::PerClass` sets the weights yourself.
- **`TimeSeriesSplit`**: folds for data in time order, where a model is
  always tested on rows later than those it trained on. Optional gap,
  test size and moving training window.
- **Random search**: `random_search` and `random_search_pipeline` try a
  chosen number of random settings instead of every combination of a
  grid, drawing each from a list, a range or a log scale
  (`ParamDistribution`).
- A grid with a parameter that has no values is now an error, not a
  panic.

## 0.1.0 — 2026-11-15

The first release with promises. From here on:

- **The public surface is stable within 0.1.x.** Code written against
  0.1.0 keeps compiling with every later 0.1.x.
- **Saved models keep loading.** A file saved by any 0.1.x release loads
  and predicts the same in every later 0.1.x.
- **Results are reproducible.** The same data, settings and seed give a
  byte-identical saved model, on any number of cores.

What the release contains:

- **Data**: `Table` (read from CSV), `ModelSpec` and `ModelData` to name
  features, targets, weights and groups.
- **Preprocessing**: `Imputer`, `CategoricalImputer`, `StandardScaler`,
  `OneHotEncoder`, combined with `Chain` and `ColumnTransformer`.
- **Models**: random forest, gradient boosting and a linear model, for
  classification and regression. Both take several targets at once.
  Boosting has row and feature subsampling, L2 regularisation and early
  stopping on held-out rows.
- **Pipelines**: `Pipeline` fits the preprocessing and the model
  together, so nothing leaks from the rows held out.
- **Model selection**: train/test split, `KFold`, `StratifiedKFold`,
  `GroupKFold`, cross-validation and grid search.
- **Metrics** for classification and regression, by name through
  `scorer`.
- **Saving and loading** fitted pipelines as JSON.
- **Reading a fitted model**: every tree can be walked node by node.

New since 0.0.3:

- **Linear model** (`LinearModelSpec`): least squares for regression,
  logistic regression for classification, with optional L2
  regularisation. Coefficients are reported in the features' own units
  and by name. It is the plain baseline to compare the tree models with.
- **Classifiers take several targets** (multi-label): name several
  class columns as targets and `predict` returns one column of labels
  per target. `predict_proba` puts each target's class probabilities
  side by side, and `target_classes()` says which columns are which.
- **`CategoricalImputer`**: fills missing labels in text, categorical
  and true/false columns with the most frequent value or a label of
  your choice, such as "missing".
- **Gradient boosting** gained `feature_fraction` (each round uses a
  random part of the features) and `l2_regularization` (leaves with
  little data predict smaller corrections). Both are off by default, so
  existing settings give the same model as before.
- **Gradient boosting's feature importances changed**: each split now
  counts by how much it improved the fit, so the early trees, which do
  most of the work, count for most. Before, every tree counted the
  same, which made the importances too even. Predictions are unaffected.
- **`testing::check_transformer`**: the conformance checks for your own
  preprocessing steps, as `check_estimator` is for models.
- A second complete example, `examples/housing.rs`: a regression study
  that starts from the linear baseline.
- **`spec.set_param(..)` now compiles with the prelude imported.** It
  was ambiguous between two traits; the internal one's method is now
  `AnyEstimator::set_param_boxed`.
- **Documentation**: every public item is documented, and every type
  and function has an example that is run as a test.
- The code is formatted with `rustfmt`, and every change is tested on
  Linux and macOS and on the minimum supported Rust version, 1.85.
