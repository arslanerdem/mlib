use mlib::prelude::*;
use mlib::random::Rng;

/// `n` rows, 3 uniform features in [0, 1).
fn features(n: usize, seed: u64) -> Array2<f64> {
    let mut rng = Rng::new(seed, 0);
    Array2::from_shape_fn((n, 3), |_| rng.next_u64() as f64 / u64::MAX as f64)
}

/// Uniform noise in [-0.5, 0.5), one value per row.
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed, 99);
    (0..n).map(|_| rng.next_u64() as f64 / u64::MAX as f64 - 0.5).collect()
}

/// The target is 3·x0 plus a little noise; x1 and x2 do not matter.
fn driven_by_first(n: usize, seed: u64) -> EncodedData {
    let (x, noise) = (features(n, seed), noise(n, seed));
    let y = Array2::from_shape_fn((n, 1), |(i, _)| 3.0 * x[[i, 0]] + 0.5 * noise[i]);
    EncodedData::new(x, y).unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() < tolerance
}

#[test]
fn a_feature_that_drives_the_target_scores_high_and_noise_scores_nothing() {
    let train = driven_by_first(500, 1);
    let test = driven_by_first(500, 2);
    let model = LinearModelSpec::regressor().build().unwrap().fit(&train).unwrap();

    let importance = permutation_importance(&model, &test, 10, 42).unwrap();
    assert!(close(importance.baseline_score(), model.score(&test).unwrap(), 1e-12));
    assert_eq!(importance.feature_names(), ["x0", "x1", "x2"]);

    let means = importance.importances_mean();
    assert!(means[0] > 1.5, "x0 drop: {}", means[0]);
    assert!(means[1].abs() < 0.01, "x1 drop: {}", means[1]);
    assert!(means[2].abs() < 0.01, "x2 drop: {}", means[2]);
    assert_eq!(importance.ranked()[0].0, "x0");
    // The driving feature's drops are steady; the noise features' are not just small but tight.
    assert!(importance.importances_std()[0] < 0.1);
    assert_eq!(importance.importances()[0].len(), 10);
}

#[test]
fn classification_importance_finds_the_driving_feature() {
    // The class is x0 > 0.5, with a few labels flipped; x1 and x2 are noise.
    let make = |n: usize, seed: u64| {
        let (x, noise) = (features(n, seed), noise(n, seed));
        let y = Array2::from_shape_fn((n, 1), |(i, _)| ((x[[i, 0]] > 0.5) != (noise[i] > 0.45)) as u8 as f64);
        EncodedData::new(x, y).unwrap()
    };
    let (train, test) = (make(500, 1), make(500, 2));
    let model = RandomForestSpec::default().n_trees(50).seed(1).build().unwrap().fit(&train).unwrap();

    let importance = permutation_importance(&model, &test, 5, 42).unwrap();
    let means = importance.importances_mean();
    assert_eq!(importance.ranked()[0].0, "x0");
    assert!(means[0] > 0.3, "x0 drop: {}", means[0]);
    assert!(means[1] < means[0] / 4.0 && means[2] < means[0] / 4.0, "noise drops: {means:?}");
}

#[test]
fn real_data_ranking_matches_scikit_learn() {
    // Reference: scikit-learn 1.9.1, LinearRegression on all 20,640 rows,
    // permutation_importance(n_repeats=10, random_state=42). Its baseline
    // R² (0.6062324112) is the mlib linear model's too, so the fits agree
    // and the importances are comparable; only the shuffles differ.
    const INPUTS: [&str; 8] = [
        "median_income",
        "house_age",
        "avg_rooms",
        "avg_bedrooms",
        "population",
        "avg_occupancy",
        "latitude",
        "longitude",
    ];
    let table = Table::from_csv("tests/data/california_housing.csv").unwrap();
    let study = ModelData::new(&table, ModelSpec::new(&INPUTS, &["median_house_value"])).unwrap();
    let data =
        EncodedData::from_table(&study.x_table(), study.input_features(), study.y_matrix().unwrap(), None).unwrap();
    let model = LinearModelSpec::regressor().build().unwrap().fit(&data).unwrap();

    let importance = permutation_importance(&model, &data, 10, 42).unwrap();
    assert!(close(importance.baseline_score(), 0.6062324112, 1e-9));

    let expected_ranking = [
        "latitude",
        "longitude",
        "median_income",
        "avg_bedrooms",
        "avg_rooms",
        "house_age",
        "avg_occupancy",
        "population",
    ];
    let ranked: Vec<String> = importance.ranked().into_iter().map(|(name, _)| name).collect();
    assert_eq!(ranked, expected_ranking);

    // scikit-learn's means, in feature order. The shuffles differ, so
    // the means agree only within the spread of the repeats.
    let expected_means = [1.035361, 0.021220, 0.105440, 0.139842, 0.000035, 0.002223, 1.224955, 1.140621];
    for (found, expected) in importance.importances_mean().iter().zip(expected_means) {
        assert!(close(*found, expected, 0.03), "found {found}, expected {expected}");
    }
}

#[test]
fn the_same_seed_gives_the_same_result_and_a_different_seed_a_close_one() {
    let (train, test) = (driven_by_first(300, 1), driven_by_first(300, 2));
    let spec = RandomForestSpec::regressor().n_trees(30).seed(7).build().unwrap();
    let model = spec.fit(&train).unwrap();

    let first = permutation_importance(&model, &test, 5, 42).unwrap();
    let again = permutation_importance(&model, &test, 5, 42).unwrap();
    assert_eq!(first, again);

    // A refit with the same seed is the same model, so the same importance.
    let refitted = spec.fit(&train).unwrap();
    assert_eq!(first, permutation_importance(&refitted, &test, 5, 42).unwrap());

    // A different seed shuffles differently but lands in the same place.
    let other = permutation_importance(&model, &test, 5, 43).unwrap();
    assert_ne!(first.importances(), other.importances());
    assert!(close(first.importances_mean()[0], other.importances_mean()[0], 0.1));
    assert_eq!(first.ranked()[0].0, other.ranked()[0].0);
}

#[test]
fn asking_for_more_repeats_keeps_the_earlier_ones() {
    let (train, test) = (driven_by_first(200, 1), driven_by_first(200, 2));
    let model = LinearModelSpec::regressor().build().unwrap().fit(&train).unwrap();

    let few = permutation_importance(&model, &test, 2, 42).unwrap();
    let many = permutation_importance(&model, &test, 5, 42).unwrap();
    for (few_drops, many_drops) in few.importances().iter().zip(many.importances()) {
        assert_eq!(&many_drops[..2], few_drops.as_slice());
    }
}

#[test]
fn one_repeat_works_and_has_no_spread() {
    let (train, test) = (driven_by_first(200, 1), driven_by_first(200, 2));
    let model = LinearModelSpec::regressor().build().unwrap().fit(&train).unwrap();

    let importance = permutation_importance(&model, &test, 1, 42).unwrap();
    assert!(importance.importances().iter().all(|drops| drops.len() == 1));
    assert_eq!(importance.importances_std(), [0.0, 0.0, 0.0]);
    assert_eq!(importance.ranked()[0].0, "x0");
}

#[test]
fn no_repeats_and_no_rows_are_refused() {
    let data = driven_by_first(50, 1);
    let model = LinearModelSpec::regressor().build().unwrap().fit(&data).unwrap();
    assert!(permutation_importance(&model, &data, 0, 42).is_err());

    let empty = EncodedData::new(Array2::zeros((0, 3)), Array2::zeros((0, 1))).unwrap();
    assert!(permutation_importance(&model, &empty, 5, 42).is_err());
}

#[test]
fn several_targets_are_averaged() {
    // Two exact targets: the first is x0, the second x1; x2 is noise.
    // Shuffling x0 wrecks the first target (R² 1 → about -1) and leaves
    // the second, so the averaged drop is about 1.
    let make = |n: usize, seed: u64| {
        let x = features(n, seed);
        let y = Array2::from_shape_fn((n, 2), |(i, target)| if target == 0 { 2.0 * x[[i, 0]] } else { x[[i, 1]] });
        EncodedData::new(x, y).unwrap()
    };
    let (train, test) = (make(300, 1), make(300, 2));
    let model = LinearModelSpec::regressor().build().unwrap().fit(&train).unwrap();

    let importance = permutation_importance(&model, &test, 10, 42).unwrap();
    assert!(close(importance.baseline_score(), 1.0, 1e-9));
    let means = importance.importances_mean();
    assert!(close(means[0], 1.0, 0.1), "x0 drop: {}", means[0]);
    assert!(close(means[1], 1.0, 0.1), "x1 drop: {}", means[1]);
    assert!(means[2].abs() < 0.01, "x2 drop: {}", means[2]);
}

#[test]
fn a_custom_scorer_is_used() {
    let (train, test) = (driven_by_first(300, 1), driven_by_first(300, 2));
    let model = LinearModelSpec::regressor().build().unwrap().fit(&train).unwrap();

    // "r2" is the regressor's own score, so the two agree exactly.
    let by_default = permutation_importance(&model, &test, 5, 42).unwrap();
    let by_r2 = permutation_importance_with_scorer(&model, &test, 5, 42, &*scorer("r2").unwrap()).unwrap();
    assert_eq!(by_default, by_r2);

    // By RMSE the drop is in the target's units: shuffling x0 costs about 1.1.
    let by_rmse = permutation_importance_with_scorer(&model, &test, 5, 42, &*scorer("rmse").unwrap()).unwrap();
    assert!(by_rmse.importances_mean()[0] > 0.5, "x0 drop: {}", by_rmse.importances_mean()[0]);
    assert!(by_rmse.importances_mean()[1].abs() < 0.05);
    assert_eq!(by_rmse.ranked()[0].0, "x0");
}

/// 200 customers; Rome churned, Oslo stayed. Age has nothing to do with it.
fn customers(n: usize) -> Table {
    let ages: Vec<f64> = (0..n).map(|row| 20.0 + ((row * 13) % 45) as f64).collect();
    let cities: Vec<&str> = (0..n).map(|row| if row % 2 == 0 { "Oslo" } else { "Rome" }).collect();
    let churned: Vec<i64> = (0..n).map(|row| (row % 2) as i64).collect();
    Table::new(vec![
        ("age", Column::floats(&ages)),
        ("city", Column::texts(&cities)),
        ("churned", Column::ints(&churned)),
    ])
    .unwrap()
}

#[test]
fn a_pipeline_shuffles_input_columns_not_dummies() {
    let table = customers(200);
    let spec = ModelSpec::new(&["age", "city"], &["churned"]);
    let (train_rows, test_rows) = train_test_split(table.num_rows(), 0.5);
    let train_table = table.take_rows(&train_rows);
    let train = ModelData::new(&train_table, spec.clone()).unwrap();
    let test_table = table.take_rows(&test_rows);
    let test = ModelData::new(&test_table, spec).unwrap();

    let forest = RandomForestSpec::default().n_trees(50).seed(1).build().unwrap();
    let fitted = Pipeline::new(vec![Box::new(OneHotEncoder::new())], Box::new(forest)).fit(&train).unwrap();

    // Through the pipeline, "city" is one feature and it carries the target.
    let importance = permutation_importance_pipeline(&fitted, &test, 5, 42).unwrap();
    assert_eq!(importance.feature_names(), ["age", "city"]);
    assert_eq!(importance.ranked()[0].0, "city");
    assert!(importance.importances_mean()[1] > 0.3, "city drop: {}", importance.importances_mean()[1]);
    assert!(importance.importances_mean()[0].abs() < 0.05, "age drop: {}", importance.importances_mean()[0]);

    // The same study by an explicit scorer agrees on the ranking.
    let by_accuracy =
        permutation_importance_pipeline_with_scorer(&fitted, &test, 5, 42, &*scorer("accuracy").unwrap()).unwrap();
    assert_eq!(by_accuracy.ranked()[0].0, "city");

    // On the encoded data the dummies are features of their own.
    let encoded = fitted.encode_with_targets(&test).unwrap();
    let by_dummy = permutation_importance(fitted.model(), &encoded, 5, 42).unwrap();
    assert_eq!(by_dummy.feature_names(), ["age", "city=Oslo", "city=Rome"]);
}

#[test]
fn a_bare_model_and_a_pipeline_agree_on_numeric_data() {
    // No preprocessing: the pipeline's input columns are the encoded
    // features, so both paths shuffle the same things and, with the
    // same seed, get the same drops.
    let (train, test) = (driven_by_first(300, 1), driven_by_first(300, 2));
    let spec = LinearModelSpec::regressor().build().unwrap();
    let model = spec.fit(&train).unwrap();
    let by_model = permutation_importance(&model, &test, 5, 42).unwrap();

    let table = |data: &EncodedData| {
        Table::new(vec![
            ("x0", Column::floats(&data.x.column(0).to_vec())),
            ("x1", Column::floats(&data.x.column(1).to_vec())),
            ("x2", Column::floats(&data.x.column(2).to_vec())),
            ("y", Column::floats(&data.y.column(0).to_vec())),
        ])
        .unwrap()
    };
    let model_spec = ModelSpec::new(&["x0", "x1", "x2"], &["y"]);
    let train_table = table(&train);
    let test_table = table(&test);
    let fitted =
        Pipeline::new(vec![], Box::new(spec)).fit(&ModelData::new(&train_table, model_spec.clone()).unwrap()).unwrap();
    let by_pipeline =
        permutation_importance_pipeline(&fitted, &ModelData::new(&test_table, model_spec).unwrap(), 5, 42).unwrap();

    assert_eq!(by_model, by_pipeline);
}
