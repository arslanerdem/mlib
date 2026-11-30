//! Class weights: making a rare class count.

use mlib::prelude::*;

const HOUSING_INPUTS: [&str; 8] =
    ["median_income", "house_age", "avg_rooms", "avg_bedrooms", "population", "avg_occupancy", "latitude", "longitude"];

/// California housing with a rare class: 1 for the dearest tenth of the
/// districts (2,066 of 20,640 — the cut value is shared by districts
/// either side of the tenth), 0 for the rest.
fn dearest_tenth() -> EncodedData {
    let table = Table::from_csv("tests/data/california_housing.csv").unwrap();
    let study = ModelData::new(&table, ModelSpec::new(&HOUSING_INPUTS, &["median_house_value"])).unwrap();
    let mut data =
        EncodedData::from_table(&study.x_table(), study.input_features(), study.y_matrix().unwrap(), None).unwrap();
    let mut values = data.y.column(0).to_vec();
    values.sort_unstable_by(f64::total_cmp);
    // The 90th percentile, interpolated as numpy does.
    let position = 0.9 * (values.len() - 1) as f64;
    let lower = position.floor() as usize;
    let cut = values[lower] + (position - lower as f64) * (values[lower + 1] - values[lower]);
    data.y.mapv_inplace(|value| (value >= cut) as u8 as f64);
    assert_eq!(data.y.sum(), 2066.0);
    data
}

/// The first 8,000 rows and the last 2,000.
fn split(data: &EncodedData) -> (EncodedData, EncodedData) {
    (data.take_rows(&(0..8000).collect::<Vec<_>>()), data.take_rows(&(8000..10000).collect::<Vec<_>>()))
}

fn recall_on(model: &dyn Predictor, data: &EncodedData) -> f64 {
    recall_score(&data.target().unwrap(), &model.predict_single(data).unwrap())
}

/// The weight scikit-learn's "balanced" gives each row.
fn balanced_weights(data: &EncodedData) -> Vec<f64> {
    balanced_weights_of(&data.target().unwrap())
}

/// The weight scikit-learn's "balanced" gives each row of one target.
fn balanced_weights_of(y: &[f64]) -> Vec<f64> {
    let n_ones = y.iter().sum::<f64>();
    let n = y.len() as f64;
    y.iter().map(|&class| if class == 1.0 { n / (2.0 * n_ones) } else { n / (2.0 * (n - n_ones)) }).collect()
}

/// California housing with two rare classes: 1 for the dearest tenth
/// of the districts in the first target, 1 for the cheapest tenth in
/// the second (2,066 ones each of 20,640).
fn dearest_and_cheapest_tenths() -> EncodedData {
    let mut data = dearest_tenth();
    let table = Table::from_csv("tests/data/california_housing.csv").unwrap();
    let study = ModelData::new(&table, ModelSpec::new(&HOUSING_INPUTS, &["median_house_value"])).unwrap();
    let values = study.y_matrix().unwrap().column(0).to_vec();
    let mut sorted = values.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let position = 0.1 * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let cut = sorted[lower] + (position - lower as f64) * (sorted[lower + 1] - sorted[lower]);
    let dearest = data.y.column(0).to_vec();
    data.y = Array2::from_shape_fn((values.len(), 2), |(row, target)| {
        if target == 0 {
            dearest[row]
        } else {
            (values[row] <= cut) as u8 as f64
        }
    });
    assert_eq!(data.y.column(1).sum(), 2066.0);
    data
}

/// Recall of the rare class in one target of a several-target model.
fn recall_on_target(model: &dyn Predictor, data: &EncodedData, target: usize) -> f64 {
    let predicted = model.predict(data).unwrap();
    let wanted: Vec<f64> = data.y.column(target).to_vec();
    let found: Vec<f64> = predicted.column(target).to_vec();
    recall_score(&wanted, &found)
}

/// A model's coefficients for one score, in standardised units.
fn standardised_coefficients_of(model: &FittedLinearModel, data: &EncodedData, score: usize) -> Vec<f64> {
    let n = data.num_rows() as f64;
    let spread = |feature: usize| {
        let column = data.x.column(feature);
        let mean = column.sum() / n;
        (column.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt()
    };
    model.coefficients(score).iter().enumerate().map(|(feature, coefficient)| coefficient * spread(feature)).collect()
}

/// A model's coefficients for standardised features, as scikit-learn
/// reports them after a `StandardScaler`.
fn standardised_coefficients(model: &FittedLinearModel, data: &EncodedData) -> Vec<f64> {
    standardised_coefficients_of(model, data, 0)
}

fn assert_all_close(found: &[f64], expected: &[f64], tolerance: f64) {
    for (found, expected) in found.iter().zip(expected) {
        assert!((found - expected).abs() < tolerance, "{found} is not within {tolerance} of {expected}");
    }
}

#[test]
fn balanced_logistic_regression_matches_scikit_learn() {
    // Reference: scikit-learn 1.9.1, LogisticRegression(C=1/50,
    // class_weight="balanced") after StandardScaler, on all 20,640 rows.
    let data = dearest_tenth();
    let spec = LinearModelSpec::new().l2_regularization(50.0).tolerance(1e-8).max_iterations(1000);

    let balanced = spec.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();
    assert!(balanced.converged());
    let expected = [
        1.9398362195,
        0.5724581140,
        -0.9261120170,
        1.1396812337,
        -0.1299617081,
        -1.9888356578,
        -1.9362364557,
        -1.7039260163,
    ];
    assert_all_close(&standardised_coefficients(&balanced, &data), &expected, 1e-4);
    assert!((recall_on(&balanced, &data) - 0.8334946757).abs() < 1e-9);
    assert!((balanced.score(&data).unwrap() - 0.8425387597).abs() < 1e-9);

    // class_weight={1: 5.0}: the class that is not named weighs 1.
    let five_to_one = ClassWeight::PerClass(vec![(1.0, 5.0)]);
    let weighted = spec.clone().class_weight(five_to_one).build().unwrap().fit(&data).unwrap();
    let expected = [
        1.9937408041,
        0.6069220471,
        -0.9396023104,
        1.1429257033,
        -0.0913985917,
        -2.4338686584,
        -2.0935771337,
        -1.8411181232,
    ];
    assert_all_close(&standardised_coefficients(&weighted, &data), &expected, 1e-4);
    assert!((recall_on(&weighted, &data) - 0.7391093901).abs() < 1e-9);

    // Without weights most of the rare class is missed (scikit-learn: 0.3993).
    let plain = spec.build().unwrap().fit(&data).unwrap();
    assert!((recall_on(&plain, &data) - 0.3993223621).abs() < 1e-9);
}

#[test]
fn balanced_is_the_same_as_weighting_the_rows_by_hand() {
    let data = dearest_tenth().take_rows(&(0..3000).collect::<Vec<_>>());
    let mut by_hand = data.clone();
    by_hand.weights = Some(balanced_weights(&data));

    let forest = RandomForestSpec::default().n_trees(10).max_depth(Some(6)).seed(3);
    let balanced = forest.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();
    assert_eq!(balanced, forest.build().unwrap().fit(&by_hand).unwrap());

    let boosting = GradientBoostingSpec::default().n_rounds(20).subsample(0.8).seed(3);
    let balanced = boosting.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();
    assert_eq!(balanced, boosting.build().unwrap().fit(&by_hand).unwrap());

    // The linear model agrees too, though not to the last digit: by hand,
    // the weights also enter the scale it measures the features on.
    let linear = LinearModelSpec::default().tolerance(1e-7).max_iterations(2000);
    let balanced = linear.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();
    let by_hand = linear.build().unwrap().fit(&by_hand).unwrap();
    for (balanced, by_hand) in balanced.coefficients(0).iter().zip(by_hand.coefficients(0)) {
        assert!((balanced - by_hand).abs() < 1e-4 * by_hand.abs().max(1e-3), "{balanced} vs {by_hand}");
    }
}

#[test]
fn class_weights_multiply_sample_weights() {
    let mut data = dearest_tenth().take_rows(&(0..3000).collect::<Vec<_>>());
    let class_weights = balanced_weights(&data);
    let sample_weights: Vec<f64> = (0..3000).map(|row| 1.0 + (row % 3) as f64).collect();
    let mut by_hand = data.clone();
    by_hand.weights = Some(sample_weights.iter().zip(&class_weights).map(|(sample, class)| sample * class).collect());
    data.weights = Some(sample_weights);

    let boosting = GradientBoostingSpec::default().n_rounds(20).seed(3);
    let balanced = boosting.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();
    assert_eq!(balanced, boosting.build().unwrap().fit(&by_hand).unwrap());
}

#[test]
fn a_balanced_model_finds_more_of_the_rare_class_on_new_rows() {
    let (train, test) = split(&dearest_tenth());

    let forest = RandomForestSpec::default().n_trees(50).max_depth(Some(6)).seed(1);
    let plain = forest.clone().build().unwrap().fit(&train).unwrap();
    let balanced = forest.class_weight(ClassWeight::Balanced).build().unwrap().fit(&train).unwrap();
    let (plain, balanced) = (recall_on(&plain, &test), recall_on(&balanced, &test));
    assert!(balanced > plain + 0.2, "forest: balanced {balanced}, plain {plain}");

    let boosting = GradientBoostingSpec::default().n_rounds(50).seed(1);
    let plain = boosting.clone().build().unwrap().fit(&train).unwrap();
    let balanced = boosting.class_weight(ClassWeight::Balanced).build().unwrap().fit(&train).unwrap();
    let (plain, balanced) = (recall_on(&plain, &test), recall_on(&balanced, &test));
    assert!(balanced > plain + 0.1, "boosting: balanced {balanced}, plain {plain}");
}

#[test]
fn a_class_with_zero_weight_is_never_predicted() {
    let data = dearest_tenth().take_rows(&(0..3000).collect::<Vec<_>>());
    let ignore_ones = ClassWeight::PerClass(vec![(1.0, 0.0)]);
    let forest = RandomForestSpec::default().n_trees(5).class_weight(ignore_ones).build().unwrap().fit(&data).unwrap();
    assert!(forest.predict_single(&data).unwrap().iter().all(|&class| class == 0.0));
    // The class is still known to the model.
    assert_eq!(forest.classes(), [0.0, 1.0]);
}

#[test]
fn class_weights_that_cannot_be_used_are_errors() {
    let data = dearest_tenth().take_rows(&(0..500).collect::<Vec<_>>());

    // A regressor has no classes.
    assert!(RandomForestSpec::regressor().class_weight(ClassWeight::Balanced).build().is_err());
    assert!(GradientBoostingSpec::regressor().class_weight(ClassWeight::Balanced).build().is_err());
    assert!(LinearModelSpec::regressor().class_weight(ClassWeight::Balanced).build().is_err());

    // A weight is a number, 0 or more, and a class is named once.
    let build =
        |weights: Vec<(f64, f64)>| LinearModelSpec::default().class_weight(ClassWeight::PerClass(weights)).build();
    assert!(build(vec![(1.0, -1.0)]).is_err());
    assert!(build(vec![(1.0, f64::NAN)]).is_err());
    assert!(build(vec![(1.0, 2.0), (1.0, 3.0)]).is_err());
    assert!(build(vec![(0.0, 1.0), (1.0, 3.0)]).is_ok());

    // A class the target does not have; and no weight left on any row.
    assert!(build(vec![(7.0, 2.0)]).unwrap().fit(&data).is_err());
    assert!(build(vec![(0.0, 0.0), (1.0, 0.0)]).unwrap().fit(&data).is_err());

    // Several class targets are weighted per target now.
    let mut two_targets = data.clone();
    two_targets.y =
        Array2::from_shape_fn((500, 2), |(row, target)| if target == 0 { data.y[[row, 0]] } else { (row % 2) as f64 });
    let balanced = GradientBoostingSpec::default().n_rounds(5).class_weight(ClassWeight::Balanced).build().unwrap();
    assert!(balanced.fit(&two_targets).is_ok());

    // A per-target choice must give one entry per target ...
    let build = |choice: ClassWeight| GradientBoostingSpec::default().n_rounds(5).class_weight(choice).build();
    assert!(build(ClassWeight::PerTarget(vec![ClassWeight::Balanced])).unwrap().fit(&two_targets).is_err());
    let three = ClassWeight::PerTarget(vec![ClassWeight::None, ClassWeight::None, ClassWeight::None]);
    assert!(build(three).unwrap().fit(&two_targets).is_err());
    // ... each entry naming only its own target's classes ...
    let wrong_class = ClassWeight::PerTarget(vec![ClassWeight::PerClass(vec![(7.0, 2.0)]), ClassWeight::None]);
    assert!(build(wrong_class).unwrap().fit(&two_targets).is_err());
    // ... and an entry cannot itself be per target.
    let nested = ClassWeight::PerTarget(vec![ClassWeight::PerTarget(vec![ClassWeight::None]), ClassWeight::None]);
    assert!(build(nested).is_err());
    // An entry's weights are checked like any other's.
    let negative = ClassWeight::PerTarget(vec![ClassWeight::PerClass(vec![(1.0, -1.0)]), ClassWeight::None]);
    assert!(build(negative).is_err());
    // A regressor takes no per-target weights either, unless every entry is None.
    assert!(LinearModelSpec::regressor()
        .class_weight(ClassWeight::PerTarget(vec![ClassWeight::Balanced]))
        .build()
        .is_err());
    assert!(LinearModelSpec::regressor().class_weight(ClassWeight::PerTarget(vec![ClassWeight::None])).build().is_ok());
}

#[test]
fn class_weight_can_be_set_by_name() {
    let mut forest = RandomForestSpec::default().build().unwrap();
    forest.set_param("class_weight", &"balanced".into()).unwrap();
    assert_eq!(forest.spec().class_weight, ClassWeight::Balanced);
    forest.set_param("class_weight", &"none".into()).unwrap();
    assert_eq!(forest.spec().class_weight, ClassWeight::None);
    assert!(forest.set_param("class_weight", &"heavy".into()).is_err());
    assert!(forest.set_param("class_weight", &2.into()).is_err());

    let mut boosting = GradientBoostingSpec::default().build().unwrap();
    boosting.set_param("class_weight", &"balanced".into()).unwrap();
    assert_eq!(boosting.spec().class_weight, ClassWeight::Balanced);

    let mut linear = LinearModelSpec::default().build().unwrap();
    linear.set_param("class_weight", &"balanced".into()).unwrap();
    assert_eq!(linear.spec().class_weight, ClassWeight::Balanced);

    // A regressor cannot be switched to balanced.
    let mut regressor = LinearModelSpec::regressor().build().unwrap();
    assert!(regressor.set_param("class_weight", &"balanced".into()).is_err());
}

#[test]
fn settings_saved_before_class_weights_existed_still_load() {
    // A spec as 0.1.0 wrote it has no `class_weight`.
    let old = r#"{"task":"Classification","l2_regularization":0.0,"max_iterations":200,"tolerance":1e-5}"#;
    let spec: LinearModelSpec = serde_json::from_str(old).unwrap();
    assert_eq!(spec, LinearModelSpec::default());
}

#[test]
fn balanced_with_several_targets_matches_scikit_learn() {
    // Reference: scikit-learn 1.9.1, one LogisticRegression(C=1/50,
    // class_weight="balanced") per target after StandardScaler, on all
    // 20,640 rows -- what its MultiOutputClassifier would fit, and what
    // mlib fits natively.
    let data = dearest_and_cheapest_tenths();
    let spec = LinearModelSpec::new().l2_regularization(50.0).tolerance(1e-8).max_iterations(1000);
    let balanced = spec.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();
    assert!(balanced.converged());

    let dearest = [
        1.9398362195,
        0.5724581140,
        -0.9261120170,
        1.1396812337,
        -0.1299617081,
        -1.9888356578,
        -1.9362364557,
        -1.7039260163,
    ];
    let cheapest = [
        -2.7577149824,
        -0.0055636688,
        0.4235362062,
        -0.4493654071,
        -0.2529365110,
        0.1057022299,
        2.4422226212,
        2.1083354788,
    ];
    assert_all_close(&standardised_coefficients_of(&balanced, &data, 0), &dearest, 1e-4);
    assert_all_close(&standardised_coefficients_of(&balanced, &data, 1), &cheapest, 1e-4);
    assert!((recall_on_target(&balanced, &data, 0) - 0.8334946757).abs() < 1e-9);
    assert!((recall_on_target(&balanced, &data, 1) - 0.9027105518).abs() < 1e-9);

    // Without weights most of each rare class is missed.
    let plain = spec.build().unwrap().fit(&data).unwrap();
    assert!((recall_on_target(&plain, &data, 0) - 0.3993223621).abs() < 1e-9);
    assert!((recall_on_target(&plain, &data, 1) - 0.2536302033).abs() < 1e-9);
}

#[test]
fn balanced_with_several_targets_is_the_same_as_weighting_the_rows_by_hand() {
    // A forest tree predicts every target at once, so a row's weight is
    // the product of its class weights across the targets -- the same
    // weights scikit-learn's forest uses.
    let data = dearest_and_cheapest_tenths().take_rows(&(0..3000).collect::<Vec<_>>());
    let per_target: Vec<Vec<f64>> = data.y.columns().into_iter().map(|y| balanced_weights_of(&y.to_vec())).collect();
    let product: Vec<f64> = (0..3000).map(|row| per_target[0][row] * per_target[1][row]).collect();

    let forest = RandomForestSpec::default().n_trees(10).max_depth(Some(6)).seed(3);
    let balanced = forest.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();
    let mut by_hand = data.clone();
    by_hand.weights = Some(product.clone());
    assert_eq!(balanced, forest.clone().build().unwrap().fit(&by_hand).unwrap());

    // Sample weights multiply in, as they do with one target.
    let sample_weights: Vec<f64> = (0..3000).map(|row| 1.0 + (row % 3) as f64).collect();
    let mut weighted = data.clone();
    weighted.weights = Some(sample_weights.clone());
    let balanced = forest.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&weighted).unwrap();
    let mut by_hand = data;
    by_hand.weights = Some(
        sample_weights
            .iter()
            .enumerate()
            .map(|(row, sample)| sample * per_target[0][row] * per_target[1][row])
            .collect(),
    );
    assert_eq!(balanced, forest.build().unwrap().fit(&by_hand).unwrap());
}

#[test]
fn a_balanced_model_finds_more_of_the_rare_class_in_each_target() {
    let (train, test) = split(&dearest_and_cheapest_tenths());
    let check = |plain: &dyn Predictor, balanced: &dyn Predictor, name: &str| {
        for target in 0..2 {
            let (plain, balanced) = (recall_on_target(plain, &test, target), recall_on_target(balanced, &test, target));
            assert!(balanced > plain + 0.1, "{name} target {target}: balanced {balanced}, plain {plain}");
        }
    };

    let forest = RandomForestSpec::default().n_trees(50).max_depth(Some(6)).seed(1);
    let plain = forest.clone().build().unwrap().fit(&train).unwrap();
    let balanced = forest.class_weight(ClassWeight::Balanced).build().unwrap().fit(&train).unwrap();
    check(&plain, &balanced, "forest");

    let boosting = GradientBoostingSpec::default().n_rounds(50).seed(1);
    let plain = boosting.clone().build().unwrap().fit(&train).unwrap();
    let balanced = boosting.class_weight(ClassWeight::Balanced).build().unwrap().fit(&train).unwrap();
    check(&plain, &balanced, "boosting");
    // The same fit again gives the same model, byte for byte.
    let again = GradientBoostingSpec::default()
        .n_rounds(50)
        .seed(1)
        .class_weight(ClassWeight::Balanced)
        .build()
        .unwrap()
        .fit(&train)
        .unwrap();
    assert_eq!(balanced, again);

    let linear = LinearModelSpec::default();
    let plain = linear.clone().build().unwrap().fit(&train).unwrap();
    let balanced = linear.class_weight(ClassWeight::Balanced).build().unwrap().fit(&train).unwrap();
    check(&plain, &balanced, "linear");
}

#[test]
fn per_target_choices_apply_to_their_own_target() {
    // The linear model fits each target on its own, so a per-target
    // choice changes only that target's coefficients.
    let data = dearest_and_cheapest_tenths().take_rows(&(0..3000).collect::<Vec<_>>());
    let spec = LinearModelSpec::default().tolerance(1e-7).max_iterations(2000);
    let plain = spec.clone().build().unwrap().fit(&data).unwrap();
    let balanced = spec.clone().class_weight(ClassWeight::Balanced).build().unwrap().fit(&data).unwrap();

    let mixed = spec
        .clone()
        .class_weight(ClassWeight::PerTarget(vec![ClassWeight::Balanced, ClassWeight::None]))
        .build()
        .unwrap()
        .fit(&data)
        .unwrap();
    assert_eq!(mixed.coefficients(0), balanced.coefficients(0));
    assert_eq!(mixed.coefficients(1), plain.coefficients(1));

    // A per-target PerClass entry is the same as fitting that target alone.
    let single = dearest_tenth().take_rows(&(0..3000).collect::<Vec<_>>());
    let five_to_one = ClassWeight::PerClass(vec![(1.0, 5.0)]);
    let alone = spec.clone().class_weight(five_to_one.clone()).build().unwrap().fit(&single).unwrap();
    let mixed = spec
        .class_weight(ClassWeight::PerTarget(vec![five_to_one, ClassWeight::Balanced]))
        .build()
        .unwrap()
        .fit(&data)
        .unwrap();
    assert_eq!(mixed.coefficients(0), alone.coefficients(0));
    assert_eq!(mixed.coefficients(1), balanced.coefficients(1));
}

#[test]
fn a_shared_map_applies_where_the_class_exists() {
    // Target 0 has classes {0, 1}; target 1 has {0, 1, 2}. A shared map
    // naming class 2 applies to target 1 alone.
    let base = dearest_tenth().take_rows(&(0..500).collect::<Vec<_>>());
    let first = base.y.column(0).to_vec();
    let mut data = base;
    data.y = Array2::from_shape_fn((500, 2), |(row, target)| if target == 0 { first[row] } else { (row % 3) as f64 });

    let weighted = LinearModelSpec::default().class_weight(ClassWeight::PerClass(vec![(2.0, 5.0)])).build().unwrap();
    assert!(weighted.fit(&data).is_ok());
    let forest = RandomForestSpec::default().n_trees(5).class_weight(ClassWeight::PerClass(vec![(2.0, 5.0)]));
    assert!(forest.build().unwrap().fit(&data).is_ok());

    // A class no target has is still an error.
    let bad = LinearModelSpec::default().class_weight(ClassWeight::PerClass(vec![(7.0, 2.0)])).build().unwrap();
    assert!(bad.fit(&data).is_err());
}
