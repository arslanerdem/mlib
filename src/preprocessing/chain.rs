//! `Chain`: a sequence of transformers that is itself a transformer.

use crate::encoded::Feature;
use crate::error::Result;
use crate::table::Table;
use crate::traits::{ParamValue, Transformer};
use serde::{Deserialize, Serialize};

/// Runs its steps in order — e.g. impute then scale inside one
/// `ColumnTransformer` branch.
///
/// ```
/// use mlib::prelude::*;
///
/// let train = Table::new(vec![("age", Column::Float(vec![Some(30.0), None, Some(50.0)]))])?;
/// let mut steps = Chain::new(vec![Box::new(Imputer::new(ImputeStrategy::Mean)), Box::new(StandardScaler::new())]);
/// let out = steps.fit_transform(&train)?;
/// // The missing age became the mean (40), which scaling maps to 0.
/// assert_eq!(out.column_at(0).get_f64(1), Some(0.0));
/// assert_eq!(steps.steps().len(), 2);
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Serialize, Deserialize)]
pub struct Chain {
    pub(crate) steps: Vec<Box<dyn Transformer>>,
}

impl Chain {
    /// A chain of the given steps, applied first to last.
    pub fn new(steps: Vec<Box<dyn Transformer>>) -> Chain {
        Chain { steps }
    }

    /// The steps, in the order they are applied.
    pub fn steps(&self) -> &[Box<dyn Transformer>] {
        &self.steps
    }
}

impl Clone for Chain {
    fn clone(&self) -> Chain {
        Chain { steps: self.steps.iter().map(|step| step.clone_box()).collect() }
    }
}

#[typetag::serde]
impl Transformer for Chain {
    fn fit(&mut self, table: &Table) -> Result<()> {
        self.fit_transform(table).map(|_| ())
    }

    fn fit_with_targets(&mut self, table: &Table, targets: &Table) -> Result<()> {
        self.fit_transform_with_targets(table, targets).map(|_| ())
    }

    fn transform(&self, table: &Table) -> Result<Table> {
        let mut table = table.clone();
        for step in &self.steps {
            table = step.transform(&table)?;
        }
        Ok(table)
    }

    fn fit_transform(&mut self, table: &Table) -> Result<Table> {
        let mut table = table.clone();
        for step in &mut self.steps {
            table = step.fit_transform(&table)?;
        }
        Ok(table)
    }

    /// Each step in turn is fitted on the previous step's output, and
    /// every step sees the same target table — a step that encodes
    /// columns learns from the target, one that does not ignores it.
    /// The rows never move, so the targets stay aligned throughout.
    fn fit_transform_with_targets(&mut self, table: &Table, targets: &Table) -> Result<Table> {
        let mut table = table.clone();
        for step in &mut self.steps {
            table = step.fit_transform_with_targets(&table, targets)?;
        }
        Ok(table)
    }

    fn output_columns(&self, input: &[Feature]) -> Result<Vec<Feature>> {
        let mut features = input.to_vec();
        for step in &self.steps {
            features = step.output_columns(&features)?;
        }
        Ok(features)
    }

    fn clone_box(&self) -> Box<dyn Transformer> {
        Box::new(self.clone())
    }

    /// Offers the parameter to each step; the first step that knows it takes it.
    fn set_param(&mut self, name: &str, value: &ParamValue) -> Result<()> {
        set_param_on_first(&mut self.steps, name, value)
    }
}

/// Offer a parameter to each step in turn; the first that accepts it wins.
/// If none does, the last step's error is returned.
pub(crate) fn set_param_on_first(steps: &mut [Box<dyn Transformer>], name: &str, value: &ParamValue) -> Result<()> {
    let mut outcome = Err(crate::Error::InvalidSpec(format!("unknown parameter: {name}")));
    for step in steps {
        outcome = step.set_param(name, value);
        if outcome.is_ok() {
            break;
        }
    }
    outcome
}
