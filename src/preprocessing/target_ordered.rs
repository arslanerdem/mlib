//! `TargetOrderedEncoder`: replace each category by its rank in target
//! rate, so a tree can split on "these kinds of rows" in one cut.
//!
//! One-hot encoding gives a tree only "is it Paris?" — one category at
//! a time. A pattern like "Paris and Rome behave one way, the rest
//! another" then takes several splits, fragmenting the data at each
//! one. This step orders the categories by their (smoothed) target
//! mean instead, and hands the tree the rank: a single threshold on
//! the rank separates the low-rate categories from the high-rate
//! ones. For a binary target or a regression target, the best split
//! of the categories is always a contiguous block in this order, so
//! the threshold splits express the same groupings a native
//! categorical split would.
//!
//! The ordering comes from the training targets, so the training
//! rows are encoded out-of-fold: each fold's rows are ranked by the
//! means of the other folds, and never see their own target. New rows
//! are ranked by the means of all the training data. That is why
//! `fit_transform_with_targets` and `fit_with_targets` followed by
//! `transform` honestly differ on the training rows.

use super::{category_indices, distinct_values};
use crate::encoded::Feature;
use crate::error::{Error, Result};
use crate::model_selection::StratifiedKFold;
use crate::table::{Column, DataType, Table};
use crate::traits::{ParamValue, Transformer};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Folds for the out-of-fold encoding: each fold's rows are ranked by
/// the other four fifths of the data, which keeps the means stable
/// while every row still gets an honest rank.
const DEFAULT_FOLDS: usize = 5;

/// How strongly a rare category's mean is pulled toward the global
/// mean: a category with this many rows is half its own mean, half
/// the global one. Ten rows is enough for the category to speak for
/// itself; a single row barely moves the prior.
const DEFAULT_SMOOTHING: f64 = 10.0;

/// What fitting learnt for one column: its categories in target-rate
/// order, with the smoothed mean each rank stands for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct FittedColumn {
    /// Categories ordered by smoothed target mean, ascending. A
    /// category's code is its position in this list.
    order: Vec<String>,
    /// The smoothed target mean behind each category's rank.
    means: BTreeMap<String, f64>,
}

/// Encodes every column it is given, except Float columns, which pass
/// through — Text, Categorical, Bool and Int are all treated as
/// categories, as with `OneHotEncoder`. Route columns with a
/// `ColumnTransformer` to choose which ones are encoded.
///
/// Each encoded column becomes one Float column holding the
/// category's rank, starting at 0 for the lowest target rate. A null,
/// or a category not seen at fit time, encodes as missing (`NaN`),
/// so the tree models route it down their missing-value path; put an
/// `Imputer` after this step for a model that needs complete data.
///
/// Binary classification and regression only, with one target. A
/// multi-class target is refused: the mean of class labels is
/// meaningless, so there is no honest order to learn from it. The
/// target's type says which it is — an Int or Categorical target
/// with more than two distinct values is read as classes, a Float
/// target as regression. (A regression target that happens to hold
/// whole numbers should be a Float column.)
///
/// ```
/// use mlib::prelude::*;
///
/// let table = Table::new(vec![
///     ("city", Column::texts(&["Oslo", "Rome", "Oslo", "Paris", "Rome", "Paris"])),
///     ("churned", Column::ints(&[0, 1, 0, 1, 1, 1])),
/// ])?;
/// let x = table.select(&["city"])?;
/// let y = table.select(&["churned"])?;
///
/// let mut encoder = TargetOrderedEncoder::new();
/// encoder.fit_with_targets(&x, &y)?;
/// // Oslo never churned, so it ranks first; Paris and Rome tie on
/// // rate, so the name breaks the tie.
/// assert_eq!(encoder.categories()["city"], ["Oslo", "Paris", "Rome"]);
/// let encoded = encoder.transform(&x)?;
/// assert_eq!(encoded.column("city").unwrap(), &Column::floats(&[0.0, 2.0, 0.0, 1.0, 2.0, 1.0]));
///
/// // A city not seen at fit time has no rate, so it is missing.
/// let new = Table::new(vec![("city", Column::texts(&["Tokyo"]))])?;
/// assert!(encoder.transform(&new)?.column_at(0).get_f64(0).is_none());
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetOrderedEncoder {
    n_folds: usize,
    smoothing: f64,
    /// Learned at fit: one fitted column per encoded column, by name.
    columns: BTreeMap<String, FittedColumn>,
    fitted: bool,
}

impl Default for TargetOrderedEncoder {
    fn default() -> TargetOrderedEncoder {
        TargetOrderedEncoder {
            n_folds: DEFAULT_FOLDS,
            smoothing: DEFAULT_SMOOTHING,
            columns: BTreeMap::new(),
            fitted: false,
        }
    }
}

impl TargetOrderedEncoder {
    /// An unfitted encoder: 5 out-of-fold folds, smoothing of 10.
    pub fn new() -> TargetOrderedEncoder {
        TargetOrderedEncoder::default()
    }

    /// How many folds the out-of-fold encoding splits the training
    /// rows into (at least 2). More folds give each row a rank learnt
    /// from more of the data; fewer give each fold more rows of its own.
    pub fn with_n_folds(mut self, n_folds: usize) -> TargetOrderedEncoder {
        self.n_folds = n_folds;
        self
    }

    /// How strongly a rare category's mean is pulled toward the global
    /// mean (at least 0). 0 is no smoothing: a category's rank is its
    /// raw mean, whatever its size.
    pub fn with_smoothing(mut self, smoothing: f64) -> TargetOrderedEncoder {
        self.smoothing = smoothing;
        self
    }

    /// The fold count for the out-of-fold encoding.
    pub fn n_folds(&self) -> usize {
        self.n_folds
    }

    /// The smoothing strength (pseudo-count).
    pub fn smoothing(&self) -> f64 {
        self.smoothing
    }

    /// The categories learnt for each encoded column at fit time, in
    /// target-rate order — the list a code is a position in. Empty
    /// before `fit_with_targets`.
    pub fn categories(&self) -> BTreeMap<String, Vec<String>> {
        self.columns.iter().map(|(name, fitted)| (name.clone(), fitted.order.clone())).collect()
    }

    /// The smoothed target mean behind each category's rank, per
    /// encoded column. Empty before `fit_with_targets`.
    pub fn means(&self) -> BTreeMap<String, BTreeMap<String, f64>> {
        self.columns.iter().map(|(name, fitted)| (name.clone(), fitted.means.clone())).collect()
    }

    /// The settings must be usable: at least 2 folds, smoothing a
    /// finite number of at least 0.
    fn check_settings(&self) -> Result<()> {
        if self.n_folds < 2 {
            return Err(Error::InvalidSpec(format!("n_folds must be at least 2, got {}", self.n_folds)));
        }
        if !self.smoothing.is_finite() || self.smoothing < 0.0 {
            return Err(Error::InvalidSpec(format!(
                "smoothing must be a finite number of at least 0, got {}",
                self.smoothing
            )));
        }
        Ok(())
    }

    /// Learn the full-data ordering for every encodable column.
    /// Returns the validated target values, for the caller that also
    /// needs them (the out-of-fold encoding).
    fn fit_learn(&mut self, table: &Table, targets: &Table) -> Result<Vec<f64>> {
        self.check_settings()?;
        if table.num_rows() != targets.num_rows() {
            return Err(Error::shape(
                format!("{} rows in the targets", table.num_rows()),
                format!("{} rows", targets.num_rows()),
            ));
        }
        let y = target_values(targets)?;
        let mut columns = BTreeMap::new();
        let rows: Vec<usize> = (0..table.num_rows()).collect();
        for (name, column) in table.named_columns() {
            let Some(categories) = distinct_values(column) else { continue };
            if categories.is_empty() {
                return Err(Error::InvalidData(format!("column '{name}' has no values to encode")));
            }
            let indices = category_indices(column, &categories);
            let (order, means) = order_categories(&indices, &categories, &y, &rows, self.smoothing);
            columns.insert(name.to_string(), FittedColumn { order, means });
        }
        self.columns = columns;
        self.fitted = true;
        Ok(y)
    }

    /// Encode the training rows without each row's own target: split
    /// the rows into folds, and rank each fold's rows by the means of
    /// the other folds. A row whose category never appears outside
    /// its own fold has no out-of-fold rate, so it encodes as
    /// missing. With fewer than two rows there is no other fold to
    /// learn from, so every row encodes as missing.
    fn encode_out_of_fold(&self, table: &Table, y: &[f64]) -> Result<Table> {
        let n_rows = table.num_rows();
        let folds =
            if n_rows < 2 { Vec::new() } else { StratifiedKFold::new(self.n_folds.min(n_rows)).splits(y, n_rows) };
        let (mut names, mut columns) = (Vec::new(), Vec::new());
        for (name, column) in table.named_columns() {
            if !self.columns.contains_key(name) {
                names.push(name.to_string());
                columns.push(column.clone());
                continue;
            }
            let categories =
                distinct_values(column).expect("a fitted column was encodable at fit time, so it still is");
            let indices = category_indices(column, &categories);
            let mut encoded = vec![None; n_rows];
            for (train_rows, test_rows) in &folds {
                let (order, _) = order_categories(&indices, &categories, y, train_rows, self.smoothing);
                let code_of: std::collections::HashMap<&str, f64> =
                    order.iter().enumerate().map(|(code, category)| (category.as_str(), code as f64)).collect();
                for &row in test_rows {
                    let Some(category) = indices[row].map(|k| categories[k].as_str()) else { continue };
                    encoded[row] = code_of.get(category).copied();
                }
            }
            names.push(name.to_string());
            columns.push(Column::Float(encoded));
        }
        Table::from_parts(names, columns)
    }
}

#[typetag::serde]
impl Transformer for TargetOrderedEncoder {
    /// Refuses: without a target there is no ordering to learn. Fit
    /// through a `Pipeline`, or call `fit_with_targets` with the
    /// target table.
    fn fit(&mut self, _table: &Table) -> Result<()> {
        Err(Error::InvalidSpec(
            "TargetOrderedEncoder learns its ordering from the target — fit it through a Pipeline, \
             or call fit_with_targets with the target table"
                .to_string(),
        ))
    }

    fn fit_with_targets(&mut self, table: &Table, targets: &Table) -> Result<()> {
        self.fit_learn(table, targets).map(|_| ())
    }

    fn transform(&self, table: &Table) -> Result<Table> {
        if !self.fitted {
            return Err(Error::NotFitted);
        }
        if let Some(missing) = self.columns.keys().find(|name| table.column(name).is_none()) {
            return Err(Error::SchemaMismatch(format!("column '{missing}' was present at fit time")));
        }
        let (mut names, mut columns) = (Vec::new(), Vec::new());
        for (name, column) in table.named_columns() {
            let Some(fitted) = self.columns.get(name) else {
                names.push(name.to_string());
                columns.push(column.clone());
                continue;
            };
            // The position in the fitted order IS the code; a null or
            // an unseen category stays missing.
            let indices = category_indices(column, &fitted.order);
            let codes = indices.iter().map(|index| index.map(|code| code as f64)).collect();
            names.push(name.to_string());
            columns.push(Column::Float(codes));
        }
        Table::from_parts(names, columns)
    }

    /// The out-of-fold encoding of the training rows: each row's code
    /// comes from the other folds, never from its own target. This is
    /// deliberately different from `fit_with_targets` followed by
    /// `transform`, which ranks every row — training rows included —
    /// by the full-data means.
    fn fit_transform_with_targets(&mut self, table: &Table, targets: &Table) -> Result<Table> {
        let y = self.fit_learn(table, targets)?;
        self.encode_out_of_fold(table, &y)
    }

    fn output_columns(&self, input: &[Feature]) -> Result<Vec<Feature>> {
        if !self.fitted {
            return Err(Error::NotFitted);
        }
        Ok(input.to_vec())
    }

    fn clone_box(&self) -> Box<dyn Transformer> {
        Box::new(self.clone())
    }

    /// `n_folds`: how many folds the out-of-fold encoding uses (a
    /// whole number of at least 2). `smoothing`: the pseudo-count
    /// pulling rare categories toward the global mean (a number of at
    /// least 0).
    fn set_param(&mut self, name: &str, value: &ParamValue) -> Result<()> {
        match name {
            "n_folds" => match value {
                ParamValue::Int(folds) if *folds >= 2 => {
                    self.n_folds = *folds as usize;
                    Ok(())
                }
                other => {
                    Err(Error::InvalidSpec(format!("n_folds must be a whole number of at least 2, got {other:?}")))
                }
            },
            "smoothing" => match value {
                ParamValue::Float(smoothing) if smoothing.is_finite() && *smoothing >= 0.0 => {
                    self.smoothing = *smoothing;
                    Ok(())
                }
                ParamValue::Int(smoothing) if *smoothing >= 0 => {
                    self.smoothing = *smoothing as f64;
                    Ok(())
                }
                other => Err(Error::InvalidSpec(format!("smoothing must be a number of at least 0, got {other:?}"))),
            },
            _ => Err(Error::InvalidSpec(format!("unknown parameter: {name}"))),
        }
    }
}

/// The single target column as values, checked: exactly one target,
/// not text, no missing or non-finite values, and binary or
/// regression. A target with more than two distinct values in an Int
/// or Categorical column is read as multi-class and refused — the
/// mean of class labels is meaningless, so there is no honest order
/// to learn. A Float target is regression whatever its values, so a
/// regression target that holds whole numbers should be a Float column.
fn target_values(targets: &Table) -> Result<Vec<f64>> {
    if targets.num_columns() != 1 {
        return Err(Error::shape("one target column", format!("{} targets", targets.num_columns())));
    }
    let column = targets.column_at(0);
    if column.data_type() == DataType::Text {
        return Err(Error::TypeMismatch {
            column: "target (a target must be numeric or categorical)".to_string(),
            expected: DataType::Categorical,
            found: DataType::Text,
        });
    }
    let mut values = Vec::with_capacity(targets.num_rows());
    for i in 0..targets.num_rows() {
        values.push(
            column
                .get_f64(i)
                .ok_or_else(|| Error::InvalidData(format!("target is missing in row {i} — drop the row")))?,
        );
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Error::InvalidData("target values must be finite numbers".to_string()));
    }
    let mut distinct = values.clone();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup_by(|a, b| a == b);
    if distinct.len() > 2 && column.data_type() != DataType::Float {
        return Err(Error::InvalidData(format!(
            "target has {} distinct values, which looks like a multi-class target — \
             TargetOrderedEncoder supports binary classification and regression only; \
             for a regression target with whole-number values, use a Float column",
            distinct.len()
        )));
    }
    Ok(values)
}

/// The smoothed target mean of every category present in `rows`, and
/// the order they fall in: lowest mean first, ties by category name.
/// `indices` holds each row's position in `categories` (`None` for a
/// null). Rows with no category are left out entirely — a null says
/// nothing about any category's rate, not even the global one. A
/// category with no rows in the subset has no mean here (it cannot be
/// ranked from rows that never show it).
fn order_categories(
    indices: &[Option<usize>],
    categories: &[String],
    y: &[f64],
    rows: &[usize],
    smoothing: f64,
) -> (Vec<String>, BTreeMap<String, f64>) {
    let mut sums = vec![0.0; categories.len()];
    let mut counts = vec![0usize; categories.len()];
    let (mut total, mut n) = (0.0, 0usize);
    for &row in rows {
        let Some(category) = indices[row] else { continue };
        sums[category] += y[row];
        counts[category] += 1;
        total += y[row];
        n += 1;
    }
    let global = if n > 0 { total / n as f64 } else { 0.0 };
    let mut means: BTreeMap<String, f64> = BTreeMap::new();
    for (k, category) in categories.iter().enumerate() {
        if counts[k] == 0 {
            continue;
        }
        let smoothed = (sums[k] + smoothing * global) / (counts[k] as f64 + smoothing);
        means.insert(category.clone(), smoothed);
    }
    let mut order: Vec<String> = means.keys().cloned().collect();
    order.sort_by(|a, b| means[a].total_cmp(&means[b]).then_with(|| a.cmp(b)));
    (order, means)
}
