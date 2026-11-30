//! Permutation importance: how much each feature matters to a fitted
//! model, measured by breaking it.
//!
//! Shuffle one feature's values among the rows — the feature keeps its
//! distribution but loses its link to the target — and score again.
//! The drop from the unshuffled score is the feature's importance:
//! large for a feature the model leans on, near zero for one it
//! ignores. It works for any fitted model, which is its virtue and
//! its limit: it measures what *this* model uses, on *this* data, and
//! two correlated features share the credit, because shuffling one
//! leaves the other to carry the signal.

use crate::encoded::{rank_importances, EncodedData, Feature};
use crate::error::{Error, Result};
use crate::model_selection::score_model;
use crate::pipeline::FittedPipeline;
use crate::random::Rng;
use crate::spec::ModelData;
use crate::table::{Column, Table};
use crate::traits::{Predictor, Scorer};

/// What permutation importance found: the score before any shuffling,
/// and for each feature the score drops from shuffling it.
///
/// One drop per repeat, so the spread is visible as well as the
/// average. A feature the model ignores drops the score by about
/// nothing (a little either way, from the luck of the shuffle); a
/// feature it leans on drops it a lot. A drop can be negative when a
/// shuffle happens to help.
///
/// ```
/// use mlib::ndarray::Array2;
/// use mlib::prelude::*;
///
/// // The target is the first feature; the second is noise.
/// let x = Array2::from_shape_fn((100, 2), |(row, feature)| ((row * (feature + 3)) % 50) as f64);
/// let y = Array2::from_shape_fn((100, 1), |(row, _)| x[[row, 0]]);
/// let data = EncodedData::new(x, y)?;
/// let model = LinearModelSpec::regressor().build()?.fit(&data)?;
///
/// let importance = permutation_importance(&model, &data, 5, 42)?;
/// assert!(importance.baseline_score() > 0.999); // the fit is exact
/// assert_eq!(importance.feature_names(), ["x0", "x1"]);
/// assert!(importance.importances_mean()[0] > 0.9);
/// assert!(importance.importances_mean()[1].abs() < 0.01);
/// assert_eq!(importance.importances()[0].len(), 5); // one drop per repeat
/// assert_eq!(importance.ranked()[0].0, "x0");
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PermutationImportance {
    baseline: f64,
    features: Vec<Feature>,
    importances: Vec<Vec<f64>>,
}

impl PermutationImportance {
    /// The score on the data as it stands, before any shuffling —
    /// the number every drop is measured from.
    pub fn baseline_score(&self) -> f64 {
        self.baseline
    }

    /// The features that were shuffled, in the order the importances
    /// are listed. For a pipeline these are the input columns; for a
    /// bare model, the encoded features.
    pub fn features(&self) -> &[Feature] {
        &self.features
    }

    /// Display names for the features, in order (e.g. "age", or
    /// "sex=female" for one encoded dummy).
    pub fn feature_names(&self) -> Vec<String> {
        self.features.iter().map(Feature::display_name).collect()
    }

    /// The score drops, one list per feature, one drop per repeat:
    /// `baseline_score()` minus the score with that feature shuffled.
    pub fn importances(&self) -> &[Vec<f64>] {
        &self.importances
    }

    /// The average drop per feature, in feature order.
    pub fn importances_mean(&self) -> Vec<f64> {
        self.importances.iter().map(|drops| mean(drops)).collect()
    }

    /// The standard deviation of the drops per feature, in feature
    /// order — how much the answer moves with the luck of the
    /// shuffle. 0 with a single repeat.
    pub fn importances_std(&self) -> Vec<f64> {
        self.importances.iter().map(|drops| std(drops)).collect()
    }

    /// Feature names with their average drop, most important first.
    pub fn ranked(&self) -> Vec<(String, f64)> {
        rank_importances(&self.features, &self.importances_mean())
    }
}

/// The average of a non-empty list.
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The standard deviation of a non-empty list, as in
/// `CrossValidationResult`: the spread around the mean, over the
/// values themselves rather than a sample of them.
fn std(values: &[f64]) -> f64 {
    let average = mean(values);
    (values.iter().map(|value| (value - average).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}

/// Reject a request with nothing to shuffle or no shuffles to make.
fn check_request(n_repeats: usize, n_rows: usize) -> Result<()> {
    if n_repeats == 0 {
        return Err(Error::InvalidSpec("permutation importance needs at least one repeat".to_string()));
    }
    if n_rows == 0 {
        return Err(Error::InvalidSpec("permutation importance needs at least one row".to_string()));
    }
    Ok(())
}

/// The shared core: shuffle each feature `n_repeats` times, score,
/// and record the drops from `baseline`. `score_shuffled` scores the
/// data with the given feature's values permuted by the given
/// permutation of the rows.
fn compute_importance(
    features: Vec<Feature>,
    baseline: f64,
    n_rows: usize,
    n_repeats: usize,
    seed: u64,
    mut score_shuffled: impl FnMut(usize, &[usize]) -> Result<f64>,
) -> Result<PermutationImportance> {
    let mut importances = Vec::with_capacity(features.len());
    for feature in 0..features.len() {
        // One stream per feature, as the forest has one per tree. The
        // repeats are drawn in order, so asking for more repeats keeps
        // the earlier ones, and no scheduling can change a shuffle.
        let mut rng = Rng::new(seed, feature as u64);
        let mut drops = Vec::with_capacity(n_repeats);
        for _ in 0..n_repeats {
            let mut permutation: Vec<usize> = (0..n_rows).collect();
            rng.shuffle(&mut permutation);
            drops.push(baseline - score_shuffled(feature, &permutation)?);
        }
        importances.push(drops);
    }
    Ok(PermutationImportance { baseline, features, importances })
}

/// Permutation importance of a fitted model on encoded data, by the
/// model's own score: accuracy for a classifier, R² for a regressor,
/// averaged over the targets when there are several.
///
/// Each column of `data.x` is shuffled on its own, so the features
/// are the encoded ones the model was fitted on. For one-hot
/// features that means one dummy at a time — shuffling can then
/// produce rows no real category would (two dummies set, or none),
/// and each dummy gets only its own share of the credit. For the
/// importance of an input column as a whole, use
/// [`permutation_importance_pipeline`], which shuffles the column
/// before encoding.
///
/// The same seed always gives the same result, on any number of
/// cores. Five repeats is a reasonable start; more repeats steady
/// the averages.
///
/// ```
/// use mlib::ndarray::Array2;
/// use mlib::prelude::*;
///
/// // 300 rows: the target is mostly the first feature, a little the
/// // second, and the third is noise.
/// let x = Array2::from_shape_fn((300, 3), |(row, feature)| ((row * (feature + 3)) % 50) as f64);
/// let y = Array2::from_shape_fn((300, 1), |(row, _)| 3.0 * x[[row, 0]] + 0.5 * x[[row, 1]]);
/// let data = EncodedData::new(x, y)?;
///
/// let model = LinearModelSpec::regressor().build()?.fit(&data)?;
/// let importance = permutation_importance(&model, &data, 5, 42)?;
/// let ranked = importance.ranked();
/// assert_eq!(ranked[0].0, "x0");
/// assert_eq!(ranked[1].0, "x1");
/// assert!(ranked[2].1.abs() < 0.01); // noise: shuffling changes nothing
/// # Ok::<(), Error>(())
/// ```
pub fn permutation_importance(
    model: &dyn Predictor,
    data: &EncodedData,
    n_repeats: usize,
    seed: u64,
) -> Result<PermutationImportance> {
    permutation_importance_scored(data, n_repeats, seed, &|shuffled| model.score(shuffled))
}

/// Like [`permutation_importance`], but scored by a chosen metric
/// instead of the model's own score. The metric is applied to each
/// target and the results averaged, as in cross-validation, and a
/// loss (rmse, log loss, ...) is negated first so that a drop is
/// still "how much worse" — the importances are then in the metric's
/// own units.
///
/// ```
/// use mlib::ndarray::Array2;
/// use mlib::prelude::*;
///
/// // An exact line, scored by RMSE instead of R²: the drop is now in
/// // the target's own units.
/// let x = Array2::from_shape_fn((100, 2), |(row, feature)| ((row * (feature + 3)) % 50) as f64);
/// let y = Array2::from_shape_fn((100, 1), |(row, _)| 2.0 * x[[row, 0]]);
/// let data = EncodedData::new(x, y)?;
/// let model = LinearModelSpec::regressor().build()?.fit(&data)?;
///
/// let importance = permutation_importance_with_scorer(&model, &data, 5, 42, &*scorer("rmse")?)?;
/// assert!(importance.importances_mean()[0] > 10.0); // shuffling x0 wrecks the RMSE
/// assert!(importance.importances_mean()[1].abs() < 0.01);
/// # Ok::<(), Error>(())
/// ```
pub fn permutation_importance_with_scorer(
    model: &dyn Predictor,
    data: &EncodedData,
    n_repeats: usize,
    seed: u64,
    scorer: &dyn Scorer,
) -> Result<PermutationImportance> {
    permutation_importance_scored(data, n_repeats, seed, &|shuffled| score_model(model, shuffled, scorer))
}

/// Permutation importance on encoded data, scored by `score`.
fn permutation_importance_scored(
    data: &EncodedData,
    n_repeats: usize,
    seed: u64,
    score: &dyn Fn(&EncodedData) -> Result<f64>,
) -> Result<PermutationImportance> {
    check_request(n_repeats, data.num_rows())?;
    let baseline = score(data)?;
    compute_importance(data.features.clone(), baseline, data.num_rows(), n_repeats, seed, |feature, permutation| {
        let mut shuffled = data.clone();
        for (row, &from) in permutation.iter().enumerate() {
            shuffled.x[[row, feature]] = data.x[[from, feature]];
        }
        score(&shuffled)
    })
}

/// Permutation importance of a fitted pipeline, by the model's own
/// score: accuracy for a classifier, R² for a regressor, averaged
/// over the targets when there are several.
///
/// The features are the input columns — the ones the user provided.
/// Shuffling a column permutes its values in the table and runs the
/// result through the fitted steps, so everything derived from the
/// column moves together: a one-hot encoded column is shuffled as
/// one feature, and every shuffled row still holds a real category.
/// This is the honest unit for "how much does this input matter";
/// for the encoded features one by one, use
/// [`permutation_importance`] on the encoded data.
///
/// The same seed always gives the same result, on any number of
/// cores.
///
/// ```
/// use mlib::prelude::*;
///
/// // 80 customers; Rome churned, Oslo stayed. Age has nothing to do with it.
/// let ages: Vec<f64> = (0..80).map(|row| 20.0 + ((row * 13) % 45) as f64).collect();
/// let cities: Vec<&str> = (0..80).map(|row| if row % 2 == 0 { "Oslo" } else { "Rome" }).collect();
/// let churned: Vec<i64> = (0..80).map(|row| (row % 2) as i64).collect();
/// let table = Table::new(vec![
///     ("age", Column::floats(&ages)),
///     ("city", Column::texts(&cities)),
///     ("churned", Column::ints(&churned)),
/// ])?;
/// let data = ModelData::new(&table, ModelSpec::new(&["age", "city"], &["churned"]))?;
///
/// let forest = RandomForestSpec::default().n_trees(50).seed(1).build()?;
/// let fitted = Pipeline::new(vec![Box::new(OneHotEncoder::new())], Box::new(forest)).fit(&data)?;
///
/// // The features are the input columns: "city" once, not one per dummy.
/// let importance = permutation_importance_pipeline(&fitted, &data, 5, 42)?;
/// assert_eq!(importance.feature_names(), ["age", "city"]);
/// assert_eq!(importance.ranked()[0].0, "city");
/// # Ok::<(), Error>(())
/// ```
pub fn permutation_importance_pipeline(
    fitted: &FittedPipeline,
    data: &ModelData,
    n_repeats: usize,
    seed: u64,
) -> Result<PermutationImportance> {
    permutation_importance_pipeline_scored(fitted, data, n_repeats, seed, &|encoded| fitted.model().score(encoded))
}

/// Like [`permutation_importance_pipeline`], but scored by a chosen
/// metric instead of the model's own score — applied to each target
/// and averaged, with losses negated, as in cross-validation.
///
/// ```
/// use mlib::prelude::*;
///
/// // The same study as `permutation_importance_pipeline`, scored by
/// // log loss: shuffling the city now costs probability, not accuracy.
/// let ages: Vec<f64> = (0..80).map(|row| 20.0 + ((row * 13) % 45) as f64).collect();
/// let cities: Vec<&str> = (0..80).map(|row| if row % 2 == 0 { "Oslo" } else { "Rome" }).collect();
/// let churned: Vec<i64> = (0..80).map(|row| (row % 2) as i64).collect();
/// let table = Table::new(vec![
///     ("age", Column::floats(&ages)),
///     ("city", Column::texts(&cities)),
///     ("churned", Column::ints(&churned)),
/// ])?;
/// let data = ModelData::new(&table, ModelSpec::new(&["age", "city"], &["churned"]))?;
///
/// let forest = RandomForestSpec::default().n_trees(50).seed(1).build()?;
/// let fitted = Pipeline::new(vec![Box::new(OneHotEncoder::new())], Box::new(forest)).fit(&data)?;
///
/// let importance = permutation_importance_pipeline_with_scorer(&fitted, &data, 5, 42, &*scorer("log_loss")?)?;
/// assert_eq!(importance.ranked()[0].0, "city");
/// # Ok::<(), Error>(())
/// ```
pub fn permutation_importance_pipeline_with_scorer(
    fitted: &FittedPipeline,
    data: &ModelData,
    n_repeats: usize,
    seed: u64,
    scorer: &dyn Scorer,
) -> Result<PermutationImportance> {
    permutation_importance_pipeline_scored(fitted, data, n_repeats, seed, &|encoded| {
        score_model(fitted.model(), encoded, scorer)
    })
}

/// Permutation importance through a fitted pipeline, scored by `score`.
fn permutation_importance_pipeline_scored(
    fitted: &FittedPipeline,
    data: &ModelData,
    n_repeats: usize,
    seed: u64,
    score: &dyn Fn(&EncodedData) -> Result<f64>,
) -> Result<PermutationImportance> {
    check_request(n_repeats, data.num_rows())?;
    let baseline = score(&fitted.encode_with_targets(data)?)?;
    let x_columns = data.spec().x_columns.clone();
    compute_importance(data.input_features(), baseline, data.num_rows(), n_repeats, seed, |feature, permutation| {
        let shuffled = with_shuffled_column(data.table(), &x_columns[feature], permutation)?;
        let shuffled_data = ModelData::new(&shuffled, data.spec().clone())?;
        score(&fitted.encode_with_targets(&shuffled_data)?)
    })
}

/// A copy of the table with one column's values permuted among the rows.
fn with_shuffled_column(table: &Table, name: &str, permutation: &[usize]) -> Result<Table> {
    let columns: Vec<(&str, Column)> =
        table
            .named_columns()
            .map(|(column_name, column)| {
                if column_name == name {
                    (column_name, column.take(permutation))
                } else {
                    (column_name, column.clone())
                }
            })
            .collect();
    Table::new(columns)
}
