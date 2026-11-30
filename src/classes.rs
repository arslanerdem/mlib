//! Class labels: which classes each target has, and where they sit in a
//! matrix of probabilities.
//!
//! A classifier may have several targets, each with its own classes
//! (say, "colour" with three and "size" with two). Everything about the
//! classes is kept in target order, side by side:
//!
//! ```text
//! targets:           colour            size
//! classes:           [0, 1, 2,         0, 1]
//! classes_per_target [3,               2]
//! predict_proba:     three columns,    two columns     (each block sums to 1)
//! ```

use crate::encoded::EncodedData;
use crate::error::{Error, Result};
use crate::traits::{Label, ParamValue};
use crate::tree::Task;
use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// How much the rows of each class count while a classifier is fitted.
///
/// When one class is rare — fraud, churn, a default — a model can score
/// well by ignoring it. Giving its rows more weight makes mistakes on
/// them cost more. A row's class weight multiplies its sample weight,
/// if it has one.
///
/// ```
/// use mlib::ndarray::Array2;
/// use mlib::prelude::*;
///
/// // 300 rows; one in ten is of class 1, and the classes overlap.
/// let x = Array2::from_shape_fn((300, 1), |(row, _)| ((row * 7) % 30) as f64);
/// let y = Array2::from_shape_fn((300, 1), |(row, _)| if row % 10 == 0 { 1.0 } else { 0.0 });
/// let data = EncodedData::new(x, y)?;
/// let found = |model: &FittedLinearModel| -> Result<f64, Error> {
///     Ok(recall_score(&data.target()?, &model.predict_single(&data)?))
/// };
///
/// // Left alone, the model never predicts the rare class ...
/// let plain = LinearModelSpec::default().build()?.fit(&data)?;
/// assert_eq!(found(&plain)?, 0.0);
///
/// // ... balanced, each class counts for the same in total.
/// let balanced = LinearModelSpec::default().class_weight(ClassWeight::Balanced).build()?.fit(&data)?;
/// assert!(found(&balanced)? > 0.3);
///
/// // Or say what each class counts for; a class left out counts 1.
/// let costly = ClassWeight::PerClass(vec![(1.0, 20.0)]);
/// let weighted = LinearModelSpec::default().class_weight(costly).build()?.fit(&data)?;
/// assert!(found(&weighted)? > 0.3);
/// # Ok::<(), Error>(())
/// ```
///
/// With several class targets, `Balanced` balances each target by its
/// own class counts, and a `PerClass` map applies to every target that
/// has the named class. `PerTarget` gives each target a choice of its
/// own, in target order:
///
/// ```
/// use mlib::ndarray::Array2;
/// use mlib::prelude::*;
///
/// // 300 rows, two targets: the first is 1 one row in ten, the second
/// // is 1 half the time. Both follow the feature loosely.
/// let x = Array2::from_shape_fn((300, 1), |(row, _)| ((row * 7) % 30) as f64);
/// let y = Array2::from_shape_fn((300, 2), |(row, target)| {
///     let rare = x[[row, 0]] >= 27.0;
///     let common = x[[row, 0]] >= 15.0;
///     if (target == 0 && rare) || (target == 1 && common) { 1.0 } else { 0.0 }
/// });
/// let data = EncodedData::new(x, y)?;
///
/// // Balance the first target; leave the second alone.
/// let choice = ClassWeight::PerTarget(vec![ClassWeight::Balanced, ClassWeight::None]);
/// let model = LinearModelSpec::default().class_weight(choice).build()?.fit(&data)?;
/// assert_eq!(model.classes(), [0.0, 1.0, 0.0, 1.0]);
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ClassWeight {
    /// Every row counts the same. The default.
    #[default]
    None,
    /// Every class counts the same in total: a row of a class weighs
    /// `n_rows / (n_classes × rows in that class)`, as in scikit-learn.
    /// With several targets, each target is balanced by its own counts.
    Balanced,
    /// A weight for each named class, as (class label, weight) pairs. A
    /// class that is not named weighs 1. With several targets the map
    /// applies to every target that has the named class.
    PerClass(Vec<(Label, f64)>),
    /// A choice for each target, in target order: one entry per class
    /// target. An entry cannot itself be `PerTarget`.
    PerTarget(Vec<ClassWeight>),
}

impl ClassWeight {
    /// Whether this choice leaves every row counting the same.
    fn weights_nothing(&self) -> bool {
        match self {
            ClassWeight::None => true,
            ClassWeight::PerTarget(choices) => choices.iter().all(ClassWeight::weights_nothing),
            _ => false,
        }
    }

    /// Fail if the choice cannot be used for this task: class weights
    /// are for classifiers, and a weight is a number, 0 or more.
    pub(crate) fn check(&self, task: Task) -> Result<()> {
        let invalid = |message: &str| Err(Error::InvalidSpec(message.to_string()));
        match self {
            ClassWeight::None => Ok(()),
            ClassWeight::Balanced => {
                if task == Task::Regression {
                    return invalid("class_weight is for classification; a regressor has no classes");
                }
                Ok(())
            }
            ClassWeight::PerClass(weights) => {
                if task == Task::Regression {
                    return invalid("class_weight is for classification; a regressor has no classes");
                }
                if weights.iter().any(|(_, weight)| !(weight.is_finite() && *weight >= 0.0)) {
                    return invalid("every class weight must be a number, 0 or more");
                }
                let repeated =
                    |(i, (label, _)): (usize, &(Label, f64))| weights[..i].iter().any(|(earlier, _)| earlier == label);
                if weights.iter().enumerate().any(repeated) {
                    return invalid("class_weight names a class twice");
                }
                Ok(())
            }
            ClassWeight::PerTarget(choices) => {
                for choice in choices {
                    if matches!(choice, ClassWeight::PerTarget(_)) {
                        return invalid("a per-target class_weight cannot itself be per target");
                    }
                    choice.check(task)?;
                }
                Ok(())
            }
        }
    }

    /// The choice named by a parameter value: Text "none" or "balanced".
    pub(crate) fn from_param(value: &ParamValue) -> Result<ClassWeight> {
        match value {
            ParamValue::Text(text) if text == "none" => Ok(ClassWeight::None),
            ParamValue::Text(text) if text == "balanced" => Ok(ClassWeight::Balanced),
            other => Err(Error::InvalidSpec(format!("invalid value for class_weight: {other:?}"))),
        }
    }
}

/// The weight of every row for every target, `[target][row]`: its
/// sample weight (1 if there are none) times the weight of its class
/// in that target. Boosting and the linear model fit each target's
/// scores separately, so each uses its own target's weights.
pub(crate) fn weights_per_target(class_weight: &ClassWeight, data: &EncodedData) -> Result<Vec<Vec<f64>>> {
    let per_target = class_weights_per_target(class_weight, data)?;
    let sample_weight = |row: usize| data.weights.as_ref().map_or(1.0, |weights| weights[row]);
    let weights: Vec<Vec<f64>> = per_target
        .iter()
        .map(|class_weights| class_weights.iter().enumerate().map(|(row, &class)| sample_weight(row) * class).collect())
        .collect();
    let a_target_weighs_nothing = weights.iter().any(|target| !target.iter().any(|weight| *weight > 0.0));
    if !class_weight.weights_nothing() && a_target_weighs_nothing {
        return Err(Error::InvalidData("with these class weights no row has any weight".to_string()));
    }
    Ok(weights)
}

/// The weight of every row during a forest fit: its sample weight (1 if
/// there are none) times the weight of its class in every target.
/// `None` when no row is weighted at all.
///
/// A forest tree predicts every target at once, so a row has a single
/// weight: the product of its class weights across the targets, as in
/// scikit-learn.
pub(crate) fn row_weights(class_weight: &ClassWeight, data: &EncodedData) -> Result<Option<Vec<f64>>> {
    if class_weight.weights_nothing() {
        return Ok(data.weights.clone());
    }
    let per_target = class_weights_per_target(class_weight, data)?;
    let sample_weight = |row: usize| data.weights.as_ref().map_or(1.0, |weights| weights[row]);
    let weights: Vec<f64> = (0..data.num_rows())
        .map(|row| per_target.iter().fold(sample_weight(row), |weight, class_weights| weight * class_weights[row]))
        .collect();
    if !weights.iter().any(|weight| *weight > 0.0) {
        return Err(Error::InvalidData("with these class weights no row has any weight".to_string()));
    }
    Ok(Some(weights))
}

/// The class weight of every row for every target, before sample
/// weights: `[target][row]`, all ones when the choice weights nothing.
fn class_weights_per_target(class_weight: &ClassWeight, data: &EncodedData) -> Result<Vec<Vec<f64>>> {
    let n_targets = data.y.ncols();
    let choices = choices_per_target(class_weight, n_targets)?;
    if class_weight.weights_nothing() {
        return Ok(vec![vec![1.0; data.num_rows()]; n_targets]);
    }
    let found = TrainingClasses::new(data);
    // A shared map names classes across all the targets; a label none
    // of them has is probably a mistake.
    if let ClassWeight::PerClass(named) = class_weight {
        if let Some((unknown, _)) = named.iter().find(|(label, _)| !found.labels.contains(label)) {
            let message = if n_targets == 1 {
                format!("class_weight names class {unknown}, which the target does not have")
            } else {
                format!("class_weight names class {unknown}, which no target has")
            };
            return Err(Error::InvalidData(message));
        }
    }
    let blocks = blocks(found.labels.len(), &found.per_target);
    let per_target = matches!(class_weight, ClassWeight::PerTarget(_));
    choices
        .iter()
        .enumerate()
        .map(|(target, choice)| {
            let labels = &found.labels[blocks[target].clone()];
            let own_target = per_target.then_some(target);
            class_weights_for(choice, labels, &found.index_of_row[target], data.num_rows(), own_target)
        })
        .collect()
}

/// The choice for each target: a single choice stands for every
/// target; `PerTarget` gives one each.
fn choices_per_target(class_weight: &ClassWeight, n_targets: usize) -> Result<Vec<&ClassWeight>> {
    match class_weight {
        ClassWeight::PerTarget(choices) => {
            if choices.len() != n_targets {
                return Err(Error::InvalidSpec(format!(
                    "class_weight gives a choice for {} targets, and there are {}",
                    choices.len(),
                    n_targets
                )));
            }
            if choices.iter().any(|choice| matches!(choice, ClassWeight::PerTarget(_))) {
                return Err(Error::InvalidSpec("a per-target class_weight cannot itself be per target".to_string()));
            }
            Ok(choices.iter().collect())
        }
        _ => Ok(vec![class_weight; n_targets]),
    }
}

/// The class weight of every row for one target, before sample
/// weights. `own_target` is the target's number when the choice came
/// from `PerTarget`: then a named class must be one of this target's
/// own classes.
fn class_weights_for(
    choice: &ClassWeight,
    labels: &[Label],
    class_of_row: &[u32],
    n_rows: usize,
    own_target: Option<usize>,
) -> Result<Vec<f64>> {
    let weight_of_class: Vec<f64> = match choice {
        ClassWeight::None => vec![1.0; labels.len()],
        ClassWeight::Balanced => {
            let mut rows_in_class = vec![0usize; labels.len()];
            class_of_row.iter().for_each(|&class| rows_in_class[class as usize] += 1);
            let (n_rows, n_classes) = (n_rows as f64, labels.len() as f64);
            rows_in_class.iter().map(|&rows| n_rows / (n_classes * rows as f64)).collect()
        }
        ClassWeight::PerClass(named) => {
            if let Some(target) = own_target {
                if let Some((unknown, _)) = named.iter().find(|(label, _)| !labels.contains(label)) {
                    return Err(Error::InvalidData(format!(
                        "class_weight names class {unknown}, which target {target} does not have"
                    )));
                }
            }
            let weight_of =
                |label: &Label| named.iter().find(|(named, _)| named == label).map_or(1.0, |(_, weight)| *weight);
            labels.iter().map(weight_of).collect()
        }
        ClassWeight::PerTarget(_) => unreachable!("choices_per_target resolved every target's choice"),
    };
    Ok(class_of_row.iter().map(|&class| weight_of_class[class as usize]).collect())
}

/// The classes found in training data.
pub(crate) struct TrainingClasses {
    /// Every target's sorted class labels, one target after another.
    pub labels: Vec<Label>,
    /// How many classes each target has.
    pub per_target: Vec<usize>,
    /// `index_of_row[target][row]`: the row's class, as an index into
    /// that target's own classes.
    pub index_of_row: Vec<Vec<u32>>,
}

impl TrainingClasses {
    /// Read the classes off the target columns: each target's classes
    /// are its distinct values, sorted.
    pub fn new(data: &EncodedData) -> TrainingClasses {
        let mut classes = TrainingClasses { labels: Vec::new(), per_target: Vec::new(), index_of_row: Vec::new() };
        for target in data.y.columns() {
            let mut labels = target.to_vec();
            labels.sort_unstable_by(f64::total_cmp);
            labels.dedup();
            // Invariant: every value of the target is in `labels`, which was built from it.
            let index_of = |value: &f64| labels.binary_search_by(|label| label.total_cmp(value)).unwrap() as u32;
            classes.index_of_row.push(target.iter().map(index_of).collect());
            classes.per_target.push(labels.len());
            classes.labels.extend(labels);
        }
        classes
    }

    /// Fail unless every target has at least two classes to tell apart.
    pub fn need_two_each(&self) -> Result<()> {
        if self.per_target.iter().any(|&n_classes| n_classes < 2) {
            return Err(Error::InvalidData("a classifier needs at least two classes in every target".to_string()));
        }
        Ok(())
    }
}

/// Where each target's classes sit among all the classes: one range per
/// target. A model saved before classifiers took several targets has no
/// `per_target` list; all its classes belong to its one target.
pub(crate) fn blocks(n_classes: usize, per_target: &[usize]) -> Vec<Range<usize>> {
    if n_classes == 0 {
        return Vec::new();
    }
    let one_target = [n_classes];
    let per_target = if per_target.is_empty() { &one_target } else { per_target };
    let mut start = 0;
    let block = |&size: &usize| {
        start += size;
        start - size..start
    };
    per_target.iter().map(block).collect()
}

/// Each target's class labels, as a list per target.
pub(crate) fn by_target(labels: &[Label], per_target: &[usize]) -> Vec<Vec<Label>> {
    blocks(labels.len(), per_target).into_iter().map(|block| labels[block].to_vec()).collect()
}

/// Each row's most probable class label for every target, as a
/// (rows × targets) matrix. Ties go to the first class.
pub(crate) fn most_probable(probabilities: &Array2<f64>, labels: &[Label], per_target: &[usize]) -> Array2<f64> {
    let blocks = blocks(labels.len(), per_target);
    Array2::from_shape_fn((probabilities.nrows(), blocks.len()), |(row, target)| {
        let block = blocks[target].clone();
        let mut best = block.start;
        for class in block {
            if probabilities[[row, class]] > probabilities[[row, best]] {
                best = class;
            }
        }
        labels[best]
    })
}
