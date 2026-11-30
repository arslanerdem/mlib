//! Preprocessing steps: fitted objects that travel with the model.
//!
//! Each step learns its statistics from the training table at `fit` and
//! re-applies them verbatim at `transform` — the defence against
//! train/predict skew.

mod categorical_imputer;
mod chain;
mod column_transformer;
mod encoder;
mod imputer;
mod scaler;
mod target_ordered;

pub use categorical_imputer::{CategoricalFill, CategoricalImputer};
pub(crate) use chain::set_param_on_first;
pub use chain::Chain;
pub use column_transformer::{ColumnTransformer, Remainder};
pub use encoder::{HandleUnknown, OneHotEncoder};
pub use imputer::{ImputeStrategy, Imputer};
pub use scaler::StandardScaler;
pub use target_ordered::TargetOrderedEncoder;

use crate::error::{Error, Result};
use crate::table::{Column, DataType, Table};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The distinct non-null values of a column as sorted category names
/// (ints sort numerically). `None` for Float columns, which are not encoded.
pub(crate) fn distinct_values(column: &Column) -> Option<Vec<String>> {
    fn sorted<T: Ord + ToString>(values: impl Iterator<Item = T>) -> Vec<String> {
        values.collect::<BTreeSet<T>>().iter().map(T::to_string).collect()
    }
    Some(match column {
        Column::Float(_) => return None,
        Column::Int(values) => sorted(values.iter().flatten()),
        Column::Bool(values) => sorted(values.iter().flatten()),
        Column::Text(values) => sorted(values.iter().flatten()),
        Column::Categorical { codes, categories } => {
            sorted(codes.iter().flatten().map(|&code| &categories[code as usize]))
        }
    })
}

/// For each row, the position of its value in the fitted category list.
/// `None` for nulls and for values that are not in the list.
pub(crate) fn category_indices(column: &Column, categories: &[String]) -> Vec<Option<usize>> {
    let position: HashMap<&str, usize> =
        categories.iter().enumerate().map(|(k, category)| (category.as_str(), k)).collect();
    match column {
        Column::Float(values) => vec![None; values.len()],
        Column::Int(values) => {
            // Compare as integers: far cheaper than formatting every row.
            let by_value: HashMap<i64, usize> =
                position.iter().filter_map(|(text, &k)| Some((text.parse().ok()?, k))).collect();
            values.iter().map(|value| by_value.get(value.as_ref()?).copied()).collect()
        }
        Column::Bool(values) => {
            let lookup = |value: &Option<bool>| position.get(value.as_ref()?.to_string().as_str()).copied();
            values.iter().map(lookup).collect()
        }
        Column::Text(values) => values.iter().map(|value| position.get(value.as_ref()?.as_str()).copied()).collect(),
        Column::Categorical { codes, categories: dictionary } => {
            // Translate the dictionary once, then each row is a table lookup.
            let translated: Vec<Option<usize>> =
                dictionary.iter().map(|entry| position.get(entry.as_str()).copied()).collect();
            codes.iter().map(|code| translated[(*code)? as usize]).collect()
        }
    }
}

/// The numeric (Float and Int) columns of a table, as (name, values).
fn numeric_columns(table: &Table) -> impl Iterator<Item = (&str, Vec<Option<f64>>)> {
    table.named_columns().filter_map(|(name, column)| Some((name, column.to_floats()?)))
}

/// Rebuild a table, passing every value of each fitted numeric column
/// through `apply` (with that column's fitted state). Fitted columns come
/// out as Float; all other columns are passed through unchanged.
///
/// Every fitted column must be present and numeric.
fn map_fitted_columns<S>(
    table: &Table,
    fitted: &BTreeMap<String, S>,
    apply: impl Fn(&S, Option<f64>) -> Option<f64>,
) -> Result<Table> {
    if let Some(missing) = fitted.keys().find(|name| table.column(name).is_none()) {
        return Err(Error::SchemaMismatch(format!("column '{missing}' was present at fit time")));
    }
    let mut out = table.clone();
    for (column, (name, _)) in out.columns.iter_mut().zip(&table.schema.fields) {
        let Some(state) = fitted.get(name) else { continue };
        let values = column.to_floats().ok_or_else(|| Error::TypeMismatch {
            column: name.clone(),
            expected: DataType::Float,
            found: column.data_type(),
        })?;
        *column = Column::Float(values.into_iter().map(|value| apply(state, value)).collect());
    }
    for (field, column) in out.schema.fields.iter_mut().zip(&out.columns) {
        field.1 = column.data_type();
    }
    Ok(out)
}
