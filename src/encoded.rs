//! `EncodedData`: the dense numeric view a model actually trains on.
//!
//! There are two column worlds. The *input schema* is the raw table's
//! columns (`sex`, `age`). The *model-context schema* is the columns after
//! encoding (`sex=female`, `sex=male`, `age`). The model only ever sees the
//! second, and [`Feature`] is the identity of one such column.

use crate::error::{Error, Result};
use crate::table::{Column, DataType, Table};
use ndarray::{Array2, Axis};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// What kind of values a feature holds: plain numbers, or category
/// codes the trees can split on natively (see [`Feature::categorical`]).
///
/// ```
/// use mlib::prelude::*;
///
/// assert_eq!(Feature::numeric("age").kind, FeatureKind::Numeric);
/// let city = Feature::categorical("city", vec!["Oslo".to_string(), "Rome".to_string()]);
/// assert!(city.is_categorical());
/// assert_eq!(city.categories(), Some(["Oslo".to_string(), "Rome".to_string()].as_slice()));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum FeatureKind {
    /// Plain numbers.
    #[default]
    Numeric,
    /// Category codes: the value in `x` is the position of the row's
    /// category in this list (0, 1, 2, ...), or NaN for missing.
    Categorical {
        /// The category names, in code order.
        categories: Vec<String>,
    },
}

/// The identity of one model-context feature. Structured, not a string:
/// a name like `a_b_c` cannot say whether it is column `a_b` category `c`
/// or column `a` category `b_c`. Display names are derived, never parsed.
///
/// ```
/// use mlib::prelude::*;
///
/// assert_eq!(Feature::numeric("age").display_name(), "age");
/// assert_eq!(Feature::one_hot("sex", "female").display_name(), "sex=female");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Feature {
    /// Input column this feature came from.
    pub source: String,
    /// Category, for one-hot expansions. `None` for numeric features.
    pub category: Option<String>,
    /// Whether the feature holds numbers or category codes. Saved
    /// models from before categorical features existed have no such
    /// field and load as `Numeric`, which is what they were.
    #[serde(default)]
    pub kind: FeatureKind,
}

impl Feature {
    /// A feature that is an input column as it stands.
    pub fn numeric(source: &str) -> Feature {
        Feature { source: source.to_string(), category: None, kind: FeatureKind::Numeric }
    }

    /// The 0/1 feature for one category of an input column.
    pub fn one_hot(source: &str, category: &str) -> Feature {
        Feature { source: source.to_string(), category: Some(category.to_string()), kind: FeatureKind::Numeric }
    }

    /// A feature that holds category codes: the value in `x` is the
    /// position of the row's category in `categories`. The tree models
    /// split such a feature on sets of categories natively; other
    /// models refuse it (encode the column instead).
    pub fn categorical(source: &str, categories: Vec<String>) -> Feature {
        Feature { source: source.to_string(), category: None, kind: FeatureKind::Categorical { categories } }
    }

    /// Whether this feature holds category codes.
    pub fn is_categorical(&self) -> bool {
        matches!(self.kind, FeatureKind::Categorical { .. })
    }

    /// The category names, in code order, for a categorical feature.
    pub fn categories(&self) -> Option<&[String]> {
        match &self.kind {
            FeatureKind::Categorical { categories } => Some(categories),
            FeatureKind::Numeric => None,
        }
    }

    /// Display name for humans: "age", or "sex=female" for one-hot.
    pub fn display_name(&self) -> String {
        match &self.category {
            Some(category) => format!("{}={}", self.source, category),
            None => self.source.clone(),
        }
    }
}

/// Pair feature names with importances, most important first.
pub(crate) fn rank_importances(features: &[Feature], importances: &[f64]) -> Vec<(String, f64)> {
    let mut ranked: Vec<(String, f64)> =
        features.iter().map(Feature::display_name).zip(importances.iter().copied()).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
}

/// The numbers a model trains on or predicts from. A fitted pipeline
/// builds this for you; build it yourself to use a model without one.
///
/// ```
/// use mlib::ndarray::array;
/// use mlib::prelude::*;
///
/// let x = array![[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
/// let y = array![[0.0], [0.0], [1.0]];
/// let data = EncodedData::new(x, y)?;
/// assert_eq!((data.num_rows(), data.num_features()), (3, 2));
/// assert_eq!(data.feature_names(), ["x0", "x1"]);
/// assert_eq!(data.target()?, [0.0, 0.0, 1.0]);
/// assert_eq!(data.take_rows(&[2]).x, array![[3.0, 30.0]]);
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedData {
    /// (n_samples, n_features). Dense. A missing value is `NaN`, for the
    /// models that accept them (see [`EncodedData::from_table_with_missing`]).
    pub x: Array2<f64>,
    /// (n_samples, n_targets). Zero columns when there are no targets
    /// (prediction time).
    pub y: Array2<f64>,
    /// Per-row sample weights, if any.
    pub weights: Option<Vec<f64>>,
    /// The model-context features, aligned with the columns of `x`.
    pub features: Vec<Feature>,
}

impl EncodedData {
    /// Wrap matrices you built yourself. Features are named `x0`, `x1`, ...
    pub fn new(x: Array2<f64>, y: Array2<f64>) -> Result<EncodedData> {
        if x.nrows() != y.nrows() {
            return Err(Error::shape(format!("{} rows in y", x.nrows()), format!("{} rows", y.nrows())));
        }
        let features = (0..x.ncols()).map(|j| Feature::numeric(&format!("x{j}"))).collect();
        Ok(EncodedData { x, y, weights: None, features })
    }

    /// Build the dense view from a fully preprocessed table: every column
    /// must be numeric (Float, Int or Bool) with no nulls, and the columns
    /// must be exactly the given features, in order.
    pub fn from_table(
        table: &Table,
        features: Vec<Feature>,
        y: Array2<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<EncodedData> {
        EncodedData::from_table_filling(table, features, y, weights, None, false)
    }

    /// Like [`EncodedData::from_table`], but a missing value becomes
    /// `NaN` instead of an error. For models that learn from missing
    /// values themselves — the forest and gradient boosting — so that no
    /// imputing is needed first.
    ///
    /// ```
    /// use mlib::ndarray::Array2;
    /// use mlib::prelude::*;
    ///
    /// let table = Table::new(vec![("age", Column::Float(vec![Some(34.0), None]))])?;
    /// let features = vec![Feature::numeric("age")];
    /// let no_targets = Array2::zeros((2, 0));
    ///
    /// assert!(EncodedData::from_table(&table, features.clone(), no_targets.clone(), None).is_err());
    /// let data = EncodedData::from_table_with_missing(&table, features, no_targets, None)?;
    /// assert_eq!(data.x[[0, 0]], 34.0);
    /// assert!(data.x[[1, 0]].is_nan());
    /// # Ok::<(), Error>(())
    /// ```
    pub fn from_table_with_missing(
        table: &Table,
        features: Vec<Feature>,
        y: Array2<f64>,
        weights: Option<Vec<f64>>,
    ) -> Result<EncodedData> {
        EncodedData::from_table_filling(table, features, y, weights, Some(f64::NAN), false)
    }

    /// `from_table_filling` with both allowances spelled out, for a
    /// pipeline: `for_missing` is what a missing value becomes (`None`
    /// for an error), and `allow_categorical` lets a categorical
    /// feature take its codes from a Categorical (or Text) column.
    pub(crate) fn from_table_allowing(
        table: &Table,
        features: Vec<Feature>,
        y: Array2<f64>,
        weights: Option<Vec<f64>>,
        for_missing: Option<f64>,
        allow_categorical: bool,
    ) -> Result<EncodedData> {
        EncodedData::from_table_filling(table, features, y, weights, for_missing, allow_categorical)
    }

    /// The dense view of a table, with `for_missing` in place of every
    /// missing value — or an error at the first one, if there is nothing
    /// to put in its place.
    ///
    /// When `allow_categorical` is set, a feature marked categorical
    /// takes its values from a Categorical or Text column as codes:
    /// each row's category name is looked up in the feature's list, so
    /// codes mean the same thing in every table, and a name that is
    /// not in the list counts as missing. Any other Text or
    /// Categorical column is refused, as before.
    fn from_table_filling(
        table: &Table,
        features: Vec<Feature>,
        y: Array2<f64>,
        weights: Option<Vec<f64>>,
        for_missing: Option<f64>,
        allow_categorical: bool,
    ) -> Result<EncodedData> {
        let expected: Vec<String> = features.iter().map(Feature::display_name).collect();
        if table.schema.names() != expected {
            return Err(Error::SchemaMismatch(format!(
                "encoded columns {:?} do not match the expected features {:?}",
                table.schema.names(),
                expected
            )));
        }
        let (n_rows, n_columns) = (table.num_rows(), table.num_columns());
        let mut values = vec![0.0; n_rows * n_columns];
        for (j, ((name, column), feature)) in table.named_columns().zip(&features).enumerate() {
            if allow_categorical && feature.is_categorical() {
                let codes =
                    category_codes(column, feature.categories().unwrap_or(&[])).ok_or_else(|| Error::TypeMismatch {
                        column: format!("{name} (the feature expects categories)"),
                        expected: DataType::Categorical,
                        found: column.data_type(),
                    })?;
                for (i, code) in codes.into_iter().enumerate() {
                    values[i * n_columns + j] = code.map(|code| code as f64).or(for_missing).ok_or_else(|| {
                        Error::InvalidData(format!(
                            "column '{name}' has a missing value in row {i} — add an Imputer or drop the row"
                        ))
                    })?;
                }
                continue;
            }
            if matches!(column.data_type(), DataType::Text | DataType::Categorical) {
                return Err(Error::TypeMismatch {
                    column: format!("{name} (not numeric — add a OneHotEncoder for it)"),
                    expected: DataType::Float,
                    found: column.data_type(),
                });
            }
            for i in 0..n_rows {
                values[i * n_columns + j] = column.get_f64(i).or(for_missing).ok_or_else(|| {
                    Error::InvalidData(format!(
                        "column '{name}' has a missing value in row {i} — add an Imputer or drop the row"
                    ))
                })?;
            }
        }
        // Invariant: `values` was allocated with exactly n_rows * n_columns slots.
        let x = Array2::from_shape_vec((n_rows, n_columns), values).unwrap();
        if y.nrows() != n_rows {
            return Err(Error::shape(format!("{n_rows} rows in y"), format!("{} rows", y.nrows())));
        }
        Ok(EncodedData { x, y, weights, features })
    }

    /// Number of rows (samples).
    pub fn num_rows(&self) -> usize {
        self.x.nrows()
    }

    /// Number of features (columns of `x`).
    pub fn num_features(&self) -> usize {
        self.x.ncols()
    }

    /// Display names for the features, in order (e.g. "age", "sex=female").
    pub fn feature_names(&self) -> Vec<String> {
        self.features.iter().map(Feature::display_name).collect()
    }

    /// The target as a plain list, one value per row. Fails unless
    /// there is exactly one target; with several, read `y` directly.
    pub fn target(&self) -> Result<Vec<f64>> {
        if self.y.ncols() != 1 {
            return Err(Error::shape("one target column", format!("{} targets", self.y.ncols())));
        }
        Ok(self.y.column(0).to_vec())
    }

    /// The rows at the given indices (for CV folds). Panics if an index
    /// is out of range.
    pub fn take_rows(&self, indices: &[usize]) -> EncodedData {
        EncodedData {
            x: self.x.select(Axis(0), indices),
            y: self.y.select(Axis(0), indices),
            weights: self.weights.as_ref().map(|w| indices.iter().map(|&i| w[i]).collect()),
            features: self.features.clone(),
        }
    }
}

/// For each row, the position of its category in `categories` — the
/// code a categorical feature holds. `None` for a null or a name that
/// is not in the list (both count as missing). `None` overall when
/// the column holds numbers, which have no category names.
fn category_codes(column: &Column, categories: &[String]) -> Option<Vec<Option<usize>>> {
    let position: HashMap<&str, usize> =
        categories.iter().enumerate().map(|(k, category)| (category.as_str(), k)).collect();
    match column {
        Column::Categorical { codes, categories: dictionary } => {
            // Translate the column's dictionary once, then each row is a table lookup.
            let translated: Vec<Option<usize>> =
                dictionary.iter().map(|entry| position.get(entry.as_str()).copied()).collect();
            Some(codes.iter().map(|code| translated[(*code)? as usize]).collect())
        }
        Column::Text(values) => {
            Some(values.iter().map(|value| position.get(value.as_ref()?.as_str()).copied()).collect())
        }
        Column::Float(_) | Column::Int(_) | Column::Bool(_) => None,
    }
}
