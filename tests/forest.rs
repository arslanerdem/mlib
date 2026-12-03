use mlib::prelude::*;
use mlib::random::Rng;
use mlib::testing::check_estimator;

/// `n` rows, 5 uniform features in [0, 1). Only the first two matter.
fn features(n: usize, seed: u64) -> Array2<f64> {
    let mut rng = Rng::new(seed, 0);
    Array2::from_shape_fn((n, 5), |_| rng.next_u64() as f64 / u64::MAX as f64)
}

/// Class 1 inside a quadrant-shaped region — not linearly separable.
fn classification(n: usize, seed: u64) -> EncodedData {
    let x = features(n, seed);
    let y = Array2::from_shape_fn((n, 1), |(i, _)| ((x[[i, 0]] > 0.5) ^ (x[[i, 1]] > 0.5)) as u8 as f64);
    EncodedData::new(x, y).unwrap()
}

fn regression(n: usize, seed: u64) -> EncodedData {
    let x = features(n, seed);
    let y = Array2::from_shape_fn((n, 1), |(i, _)| 1000.0 + 10.0 * x[[i, 0]] + (6.0 * x[[i, 1]]).sin());
    EncodedData::new(x, y).unwrap()
}

/// Two class targets: a "colour" with three classes (10, 20, 30), set by
/// the first feature, and a yes/no "size", set by the second.
fn colour_and_size(n: usize, seed: u64) -> EncodedData {
    let x = features(n, seed);
    let y = Array2::from_shape_fn((n, 2), |(i, target)| match target {
        0 => 10.0 * ((x[[i, 0]] * 3.0).floor().min(2.0) + 1.0),
        _ => (x[[i, 1]] > 0.6) as u8 as f64,
    });
    EncodedData::new(x, y).unwrap()
}

/// The checks every classifier with several targets must pass.
fn check_colour_and_size(model: &dyn Predictor, test: &EncodedData) {
    // One column of predicted labels per target, each from its own classes.
    let predictions = model.predict(test).unwrap();
    assert_eq!(predictions.dim(), (test.num_rows(), 2));
    assert!(predictions.column(0).iter().all(|label| [10.0, 20.0, 30.0].contains(label)));
    assert!(predictions.column(1).iter().all(|label| [0.0, 1.0].contains(label)));
    assert!(model.predict_single(test).is_err());
    for target in 0..2 {
        let (truth, predicted) = (test.y.column(target).to_vec(), predictions.column(target).to_vec());
        assert!(accuracy(&truth, &predicted) > 0.9, "target {target}: {}", accuracy(&truth, &predicted));
    }
    // The default score is the accuracy averaged over the targets.
    assert!(model.score(test).unwrap() > 0.9);

    // Probabilities: the three colours, then the two sizes, side by side.
    assert_eq!(model.target_classes(), vec![vec![10.0, 20.0, 30.0], vec![0.0, 1.0]]);
    let probabilities = model.predict_proba(test).unwrap();
    assert_eq!(probabilities.dim(), (test.num_rows(), 5));
    for row in probabilities.rows() {
        let (colour, size) = (row.iter().take(3).sum::<f64>(), row.iter().skip(3).sum::<f64>());
        assert!((colour - 1.0).abs() < 1e-9 && (size - 1.0).abs() < 1e-9);
    }
}

#[test]
fn forests_pass_the_conformance_battery() {
    check_estimator(&RandomForestSpec::new().n_trees(10).build().unwrap());
    check_estimator(&RandomForestSpec::regressor().n_trees(10).build().unwrap());
    check_estimator(&RandomForestSpec::new().n_trees(10).skip_constant_features(true).build().unwrap());
    check_estimator(
        &RandomForestSpec::regressor()
            .n_trees(10)
            .max_features(MaxFeatures::Sqrt)
            .skip_constant_features(true)
            .build()
            .unwrap(),
    );
}

#[test]
fn invalid_specs_are_rejected_before_any_data_is_seen() {
    assert!(RandomForestSpec::new().n_trees(0).build().is_err());
    assert!(RandomForestSpec::new().min_samples_leaf(0).build().is_err());
    assert!(RandomForestSpec::new().max_features(MaxFeatures::Fraction(1.5)).build().is_err());

    let mut spec = RandomForestSpec::new().build().unwrap();
    assert!(spec.set_param("n_trees", &ParamValue::Int(0)).is_err());
    assert!(spec.set_param("no_such_param", &ParamValue::Int(1)).is_err());
    spec.set_param("max_depth", &ParamValue::Int(3)).unwrap();
    assert_eq!(spec.spec().max_depth, Some(3));
}

#[test]
fn classifier_learns_a_non_linear_boundary() {
    let (train, test) = (classification(2000, 1), classification(1000, 2));
    let model = RandomForestSpec::new().seed(7).build().unwrap().fit(&train).unwrap();
    let accuracy = model.score(&test).unwrap();
    assert!(accuracy > 0.93, "accuracy {accuracy}");

    // Probabilities are a distribution over the two classes.
    let probabilities = model.predict_proba(&test).unwrap();
    assert_eq!(probabilities.dim(), (1000, 2));
    assert!(probabilities.rows().into_iter().all(|row| (row.sum() - 1.0).abs() < 1e-9));

    // The two informative features carry nearly all the importance.
    let importances = model.feature_importances();
    assert!((importances.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(importances[0] + importances[1] > 0.8, "importances {importances:?}");
}

#[test]
fn classes_keep_their_original_labels() {
    let mut data = classification(500, 3);
    data.y.mapv_inplace(|class| if class == 1.0 { 9.0 } else { -4.0 });
    let model = RandomForestSpec::new().n_trees(20).build().unwrap().fit(&data).unwrap();
    assert_eq!(model.classes(), [-4.0, 9.0]);
    assert!(model.predict(&data).unwrap().iter().all(|label| *label == 9.0 || *label == -4.0));
}

#[test]
fn regressor_fits_a_smooth_function() {
    let (train, test) = (regression(2000, 1), regression(1000, 2));
    let model = RandomForestSpec::regressor().seed(1).build().unwrap().fit(&train).unwrap();
    let r2 = model.score(&test).unwrap();
    assert!(r2 > 0.97, "r2 {r2}");
    assert!(model.predict_proba(&test).is_err());
}

#[test]
fn same_seed_gives_a_byte_identical_model() {
    let data = classification(500, 1);
    let spec = RandomForestSpec::new().n_trees(20).seed(11).build().unwrap();
    let first = serde_json::to_string(&spec.fit(&data).unwrap()).unwrap();
    let second = serde_json::to_string(&spec.fit(&data).unwrap()).unwrap();
    assert_eq!(first, second);

    let other_seed = RandomForestSpec::new().n_trees(20).seed(12).build().unwrap();
    assert_ne!(first, serde_json::to_string(&other_seed.fit(&data).unwrap()).unwrap());
}

#[test]
fn depth_and_leaf_size_limits_are_respected() {
    let data = classification(1000, 1);
    let stump = RandomForestSpec::new().n_trees(5).max_depth(Some(1)).build().unwrap().fit(&data).unwrap();
    assert!(stump.trees().all(|tree| tree.n_nodes() <= 3 && tree.depth() <= 1));

    let unlimited = RandomForestSpec::new().n_trees(5).build().unwrap().fit(&data).unwrap();
    let coarse = RandomForestSpec::new().n_trees(5).min_samples_leaf(50).build().unwrap().fit(&data).unwrap();
    assert!(coarse.tree(0).n_nodes() < unlimited.tree(0).n_nodes() / 4);
}

#[test]
fn zero_weight_rows_are_ignored() {
    // Flip the labels of half the rows, then give those rows zero weight.
    let mut data = classification(1000, 1);
    for i in 0..500 {
        data.y[[i, 0]] = 1.0 - data.y[[i, 0]];
    }
    data.weights = Some((0..1000).map(|i| if i < 500 { 0.0 } else { 1.0 }).collect());
    let model = RandomForestSpec::new().seed(1).build().unwrap().fit(&data).unwrap();
    assert!(model.score(&classification(500, 9)).unwrap() > 0.85);
}

#[test]
fn many_distinct_values_are_binned_without_losing_accuracy() {
    // 20,000 distinct values per feature: far more than the 256 bins.
    let (train, test) = (classification(20_000, 4), classification(2000, 5));
    let model = RandomForestSpec::new().n_trees(30).build().unwrap().fit(&train).unwrap();
    assert!(model.score(&test).unwrap() > 0.97);
}

#[test]
fn heavily_repeated_values_still_get_fine_bins() {
    // One feature with 2,000 distinct values, each repeated 10 times, and
    // a target that needs a precise threshold on it. Quantile marks nearly
    // always land inside a run of ties; the bins must not collapse.
    let n = 20_000;
    let x = Array2::from_shape_fn((n, 1), |(i, _)| (i / 10) as f64);
    let y = Array2::from_shape_fn((n, 1), |(i, _)| ((i / 10) % 200 < 100) as u8 as f64);
    let data = EncodedData::new(x, y).unwrap();
    let model = RandomForestSpec::new().n_trees(10).build().unwrap().fit(&data).unwrap();
    assert!(model.score(&data).unwrap() > 0.95);
}

#[test]
fn real_data_reaches_the_expected_quality() {
    // The California housing data, all 20,640 districts. Real measurements
    // repeat values in ways synthetic data does not (latitude has thousands
    // of rows but only a few hundred distinct values), which once broke the
    // binning: this test scored 0.71 then, and scores 0.81 now.
    let table = Table::from_csv("tests/data/california_housing.csv").unwrap();
    let inputs = [
        "median_income",
        "house_age",
        "avg_rooms",
        "avg_bedrooms",
        "population",
        "avg_occupancy",
        "latitude",
        "longitude",
    ];
    let study = ModelData::new(&table, ModelSpec::new(&inputs, &["median_house_value"])).unwrap();
    let data =
        EncodedData::from_table(&study.x_table(), study.input_features(), study.y_matrix().unwrap(), None).unwrap();

    let (train, test) = train_test_split_shuffled(data.num_rows(), 0.8, 0);
    let model = RandomForestSpec::regressor().seed(1).build().unwrap().fit(&data.take_rows(&train)).unwrap();
    let r2 = model.score(&data.take_rows(&test)).unwrap();
    assert!(r2 > 0.75, "r2 {r2}");
}

#[test]
fn batch_prediction_matches_walking_each_row_alone() {
    // Batches walk several rows down a tree side by side. 1,003 rows leave
    // an incomplete last group, which must be handled like the rest.
    let (train, test) = (classification(2000, 1), classification(1003, 2));
    let model = RandomForestSpec::new().n_trees(15).build().unwrap().fit(&train).unwrap();
    let batch = model.predict_proba(&test).unwrap();

    for (row, probabilities) in test.x.rows().into_iter().zip(batch.rows()) {
        let row = row.to_vec();
        let mut expected = vec![0.0; 2];
        for tree in model.trees() {
            for (total, value) in expected.iter_mut().zip(tree.predict_row(&row)) {
                *total += value;
            }
        }
        let scale = 1.0 / model.n_trees() as f64;
        expected.iter_mut().for_each(|total| *total *= scale);
        assert_eq!(probabilities.to_vec(), expected);
    }
}

/// Two targets that depend on the features in different ways. The second
/// is measured in units a million times larger than the first.
fn two_targets(n: usize, seed: u64) -> EncodedData {
    let x = features(n, seed);
    let y = Array2::from_shape_fn((n, 2), |(i, target)| match target {
        0 => 10.0 * x[[i, 0]] + (6.0 * x[[i, 1]]).sin(),
        _ => 1e6 * (x[[i, 2]] - 0.5).abs(),
    });
    EncodedData::new(x, y).unwrap()
}

#[test]
fn several_targets_are_predicted_together() {
    let (train, test) = (two_targets(3000, 1), two_targets(1000, 2));
    let model = RandomForestSpec::regressor().seed(3).build().unwrap().fit(&train).unwrap();

    // One row per sample, one column per target.
    let predictions = model.predict(&test).unwrap();
    assert_eq!(predictions.dim(), (1000, 2));
    // A plain list makes no sense for two targets.
    assert!(model.predict_single(&test).is_err());

    // Both targets are learnt well, although the second one's numbers
    // are a million times larger: neither drowns out the other.
    for target in 0..2 {
        let (truth, predicted) = (test.y.column(target).to_vec(), predictions.column(target).to_vec());
        let r2 = r2_score(&truth, &predicted);
        assert!(r2 > 0.9, "target {target}: r2 {r2}");
    }
    // The model's score is the mean R² over the targets.
    assert!(model.score(&test).unwrap() > 0.9);
}

#[test]
fn a_classifier_predicts_several_targets_together() {
    let (train, test) = (colour_and_size(3000, 1), colour_and_size(1000, 2));
    let model = RandomForestSpec::new().n_trees(50).seed(1).build().unwrap().fit(&train).unwrap();
    check_colour_and_size(&model, &test);
    assert_eq!(model.classes(), [10.0, 20.0, 30.0, 0.0, 1.0]);

    // One tree serves both targets: its leaves hold all five probabilities.
    assert_eq!(model.tree(0).predict_row(&[0.1, 0.9, 0.5, 0.5, 0.5]).len(), 5);
    // The same data gives the same forest, and a saved one predicts the same.
    assert_eq!(model, RandomForestSpec::new().n_trees(50).seed(1).build().unwrap().fit(&train).unwrap());
    let loaded: FittedRandomForest = serde_json::from_str(&serde_json::to_string(&model).unwrap()).unwrap();
    assert_eq!(loaded.predict_proba(&test).unwrap(), model.predict_proba(&test).unwrap());

    // With one target, nothing changes: one list of classes, one block of columns.
    let one_target = RandomForestSpec::new().n_trees(5).build().unwrap().fit(&classification(500, 1)).unwrap();
    assert_eq!(one_target.target_classes(), vec![vec![0.0, 1.0]]);
    assert!(RandomForestSpec::regressor().n_trees(5).build().unwrap().fit(&train).unwrap().target_classes().is_empty());
}

#[test]
fn a_fitted_tree_can_be_read_node_by_node() {
    let data = classification(1000, 1);
    let model = RandomForestSpec::new().n_trees(3).max_depth(Some(2)).build().unwrap().fit(&data).unwrap();
    assert_eq!(model.n_trees(), 3);

    let tree = model.tree(0);
    assert!(tree.depth() <= 2);
    assert_eq!(tree.n_nodes(), 2 * tree.n_leaves() - 1); // every split has exactly two children

    // Follow one row by hand from the root; it must end where the tree says.
    let row = data.x.row(0).to_vec();
    let mut index = 0;
    let by_hand = loop {
        match tree.node(index) {
            Node::Split { feature, threshold, left, right } => {
                assert!(feature < 5);
                index = if row[feature] <= threshold { left } else { right };
            }
            Node::Leaf { prediction } => break prediction,
            _ => panic!("a numeric tree has no categorical splits"),
        }
    };
    assert_eq!(by_hand, tree.predict_row(&row));
    assert!((by_hand.iter().sum::<f64>() - 1.0).abs() < 1e-9); // class probabilities
}

/// Data in Covertype's shape: 44 one-hot "soil" columns tied to an
/// elevation feature (each row has exactly one soil, and the soil
/// follows the elevation), 10 continuous features, five classes.
/// The class is a band of a latent score (elevation, aspect, and a
/// per-soil effect), so the soil columns move rows across band
/// boundaries and a tree must split on them to get those rows
/// right. Once a tree splits on elevation a few times, most soil
/// columns are constant in a node.
fn wide_binary(n: usize, seed: u64) -> EncodedData {
    let mut rng = Rng::new(seed, 0);
    let mut uniform = move || rng.next_u64() as f64 / u64::MAX as f64;
    let soil_of = |elevation: f64, jitter: f64| ((elevation + jitter).clamp(0.0, 0.999) * 44.0) as usize;
    let soil_effect = |soil: usize| ((soil * 7 % 5) as f64) - 2.0; // -2..=2
    let mut x = Array2::zeros((n, 54));
    let mut y = Array2::zeros((n, 1));
    for i in 0..n {
        let elevation = uniform();
        let aspect = uniform();
        let soil = soil_of(elevation, (uniform() - 0.5) * 0.12);
        x[[i, soil]] = 1.0;
        x[[i, 44]] = elevation;
        x[[i, 45]] = aspect;
        for f in 46..54 {
            x[[i, f]] = uniform();
        }
        let latent = 0.65 * elevation + 0.35 * aspect + 0.09 * soil_effect(soil) + (uniform() - 0.5) * 0.08;
        let class = ((latent.clamp(0.0, 0.999)) * 5.0) as usize;
        y[[i, 0]] = if uniform() < 0.05 { (uniform() * 5.0) as usize as f64 } else { class as f64 };
    }
    EncodedData::new(x, y).unwrap()
}

#[test]
fn skipping_constant_features_helps_on_wide_binary_data() {
    // Deep in these trees most of the 44 soil columns are constant,
    // so without the skip most of the seven draws per node are
    // wasted on features that cannot split. With it, every draw
    // lands on a feature that can: better splits, higher accuracy,
    // and smaller trees (the leaves go pure sooner). The same
    // effect measured +0.0149 on Covertype itself
    // (implementation-notes §4n).
    let (train, test) = (wide_binary(8_000, 1), wide_binary(3_000, 2));
    let (mut off, mut on) = (0.0, 0.0);
    let (mut off_nodes, mut on_nodes) = (0, 0);
    for seed in [1, 2, 3] {
        for (skip, total, nodes) in [(false, &mut off, &mut off_nodes), (true, &mut on, &mut on_nodes)] {
            let model = RandomForestSpec::new()
                .n_trees(30)
                .seed(seed)
                .skip_constant_features(skip)
                .build()
                .unwrap()
                .fit(&train)
                .unwrap();
            *total += model.score(&test).unwrap();
            *nodes += model.trees().map(|tree| tree.n_nodes()).sum::<usize>();
        }
    }
    let (off, on) = (off / 3.0, on / 3.0);
    assert!(on > off + 0.004, "skipping constants: {on} against {off} without");
    assert!(on_nodes < off_nodes, "the skipping forest's trees are smaller: {on_nodes} against {off_nodes}");
}

#[test]
fn skipping_constants_off_is_the_old_forest() {
    // Off is the default, and off must reproduce the forest from
    // before the setting existed, bit for bit.
    let data = wide_binary(2000, 1);
    let by_default = RandomForestSpec::new().n_trees(20).seed(3).build().unwrap().fit(&data).unwrap();
    let explicit_off =
        RandomForestSpec::new().n_trees(20).seed(3).skip_constant_features(false).build().unwrap().fit(&data).unwrap();
    assert_eq!(by_default, explicit_off);

    // A spec saved before the setting existed has no such field; it
    // loads with the skip off and fits the same forest.
    let old_json = r#"{"task":"Classification","n_trees":20,"max_depth":null,"max_features":"Sqrt","min_samples_leaf":1,"bootstrap":true,"seed":3,"class_weight":"None"}"#;
    let old_spec: RandomForestSpec = serde_json::from_str(old_json).unwrap();
    assert!(!old_spec.skip_constant_features);
    assert_eq!(old_spec.build().unwrap().fit(&data).unwrap(), by_default);
}

#[test]
fn skipping_constants_is_deterministic() {
    let data = wide_binary(3000, 1);
    let spec = RandomForestSpec::new().n_trees(20).seed(5).skip_constant_features(true).build().unwrap();
    let saved = |fitted: &FittedRandomForest| serde_json::to_string(fitted).unwrap();
    assert_eq!(saved(&spec.fit(&data).unwrap()), saved(&spec.fit(&data).unwrap()));

    // The number of cores must not change the forest.
    let fit = || spec.fit(&data).unwrap();
    let on_one_core = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(fit);
    let on_four_cores = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(fit);
    assert_eq!(saved(&on_one_core), saved(&on_four_cores));
}

#[test]
fn predictions_do_not_depend_on_the_number_of_cores() {
    // Prediction sums the trees in chunks over blocks of rows; the
    // chunking must not change a single number, on any core count.
    let data = wide_binary(5000, 2);
    let forest = RandomForestSpec::new().n_trees(20).seed(5).build().unwrap().fit(&data).unwrap();
    let on_one_core = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| forest.predict_proba(&data).unwrap());
    let on_four_cores = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| forest.predict_proba(&data).unwrap());
    assert_eq!(on_one_core, on_four_cores);
}

#[test]
fn skip_constant_features_can_be_set_by_name() {
    let mut spec = RandomForestSpec::new().build().unwrap();
    assert!(!spec.spec().skip_constant_features);
    spec.set_param("skip_constant_features", &ParamValue::Bool(true)).unwrap();
    assert!(spec.spec().skip_constant_features);
    spec.set_param("skip_constant_features", &ParamValue::Bool(false)).unwrap();
    assert!(!spec.spec().skip_constant_features);
    assert!(spec.set_param("skip_constant_features", &ParamValue::Int(1)).is_err());
}
