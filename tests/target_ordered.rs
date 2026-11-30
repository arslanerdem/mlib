//! `TargetOrderedEncoder`: the order follows the target, the training
//! rows are encoded out-of-fold, and anything without a rate is missing.

use mlib::prelude::*;

/// Six rows: Oslo never churns, Paris and Rome mostly do. The global
/// churn rate is 4/6, so with the default smoothing of 10 the smoothed
/// means are Oslo 5/9 and Paris and Rome 13/18 each — a tie the name
/// breaks, Paris before Rome.
fn city_table() -> (Table, Table) {
    let x = Table::new(vec![
        ("city", Column::texts(&["Oslo", "Rome", "Oslo", "Paris", "Rome", "Paris"])),
        ("pclass", Column::ints(&[3, 1, 3, 2, 1, 2])),
        ("fare", Column::floats(&[7.0, 71.0, 8.0, 53.0, 26.0, 13.0])),
    ])
    .unwrap();
    let y = Table::new(vec![("churned", Column::ints(&[0, 1, 0, 1, 1, 1]))]).unwrap();
    (x, y)
}

#[test]
fn ordering_follows_the_target_rate() {
    let (x, y) = city_table();
    let mut encoder = TargetOrderedEncoder::new();
    encoder.fit_with_targets(&x, &y).unwrap();

    assert_eq!(encoder.categories()["city"], ["Oslo", "Paris", "Rome"]);
    // Pclass 3 never churns; 1 and 2 tie at the same rate.
    assert_eq!(encoder.categories()["pclass"], ["3", "1", "2"]);
    // The smoothed means behind the ranks.
    assert!((encoder.means()["city"]["Oslo"] - 5.0 / 9.0).abs() < 1e-9);
    assert!((encoder.means()["city"]["Rome"] - 13.0 / 18.0).abs() < 1e-9);

    let encoded = encoder.transform(&x).unwrap();
    assert_eq!(encoded.column("city").unwrap(), &Column::floats(&[0.0, 2.0, 0.0, 1.0, 2.0, 1.0]));
    assert_eq!(encoded.column("pclass").unwrap(), &Column::floats(&[0.0, 1.0, 0.0, 2.0, 1.0, 2.0]));
    // Float columns pass through untouched.
    assert_eq!(encoded.column("fare").unwrap(), x.column("fare").unwrap());
}

#[test]
fn smoothing_pulls_rare_categories_toward_the_global_mean() {
    // One rare row that never churns, a common category at 0.7, and a
    // category that always churns. The global rate is 34/41, so with
    // smoothing the rare row's mean is pulled up past the common
    // category's; without it, the rare row ranks first on its raw 0.
    let mut cities = vec!["rare"];
    let mut y = vec![0];
    for i in 0..20 {
        cities.push("common");
        y.push(if i < 14 { 1 } else { 0 });
    }
    for _ in 0..20 {
        cities.push("always");
        y.push(1);
    }
    let x = Table::new(vec![("city", Column::texts(&cities))]).unwrap();
    let y = Table::new(vec![("churned", Column::ints(&y))]).unwrap();

    let mut smoothed = TargetOrderedEncoder::new();
    smoothed.fit_with_targets(&x, &y).unwrap();
    assert_eq!(smoothed.categories()["city"], ["common", "rare", "always"]);

    let mut raw = TargetOrderedEncoder::new().with_smoothing(0.0);
    raw.fit_with_targets(&x, &y).unwrap();
    assert_eq!(raw.categories()["city"], ["rare", "common", "always"]);
}

#[test]
fn out_of_fold_encoding_uses_only_the_other_folds() {
    // Two "swing" rows with opposite targets, between ten low rows
    // (all 0) and ten high rows (all 1). StratifiedKFold deals each
    // class round-robin across the two folds, so the y=0 swing row
    // lands in fold 0 and the y=1 swing row in fold 1 — each is
    // encoded from a fold whose only swing row is the other one.
    //
    // Fold 0's train sees swing only at y=1, so swing ranks with high
    // (code 2); fold 1's train sees swing only at y=0, so swing ranks
    // with low (code 1). Computed in-sample, both swing rows would
    // get the same code (1) from their shared mean of 0.5 — so this
    // test fails if the means ever come from the rows being encoded.
    let mut cities = vec!["swing"];
    let mut y = vec![0];
    for _ in 0..10 {
        cities.push("low");
        y.push(0);
    }
    for _ in 0..10 {
        cities.push("high");
        y.push(1);
    }
    cities.push("swing");
    y.push(1);
    let x = Table::new(vec![("city", Column::texts(&cities))]).unwrap();
    let y = Table::new(vec![("churned", Column::ints(&y))]).unwrap();

    let mut encoder = TargetOrderedEncoder::new().with_n_folds(2).with_smoothing(0.0);
    let out_of_fold = encoder.fit_transform_with_targets(&x, &y).unwrap();
    let codes = out_of_fold.column_at(0);
    assert_eq!(codes.get_f64(0), Some(2.0), "the y=0 swing row is ranked by the y=1 swing row");
    assert_eq!(codes.get_f64(21), Some(1.0), "the y=1 swing row is ranked by the y=0 swing row");
    for row in 1..11 {
        assert_eq!(codes.get_f64(row), Some(0.0), "low rows rank first in both folds");
    }

    // The full-data encoding gives both swing rows the same code, from
    // their shared mean — so the two encodings honestly differ.
    let in_sample = encoder.transform(&x).unwrap();
    assert_eq!(in_sample.column_at(0).get_f64(0), Some(1.0));
    assert_eq!(in_sample.column_at(0).get_f64(21), Some(1.0));
    assert_ne!(out_of_fold, in_sample);
}

#[test]
fn unseen_categories_and_nulls_encode_as_missing() {
    let (x, y) = city_table();
    let x = x.select(&["city"]).unwrap();
    let mut encoder = TargetOrderedEncoder::new();
    encoder.fit_with_targets(&x, &y).unwrap();

    let new = Table::new(vec![("city", Column::Text(vec![Some("Tokyo".to_string()), Some("Oslo".to_string()), None]))])
        .unwrap();
    let encoded = encoder.transform(&new).unwrap();
    assert_eq!(
        encoded.column("city").unwrap(),
        &Column::Float(vec![None, Some(0.0), None]),
        "an unseen city and a null both have no rate"
    );

    // Nulls at fit time are left out of the means, not treated as a category.
    let with_null =
        Table::new(vec![("city", Column::Text(vec![Some("Oslo".to_string()), None, Some("Rome".to_string())]))])
            .unwrap();
    let y = Table::new(vec![("churned", Column::ints(&[0, 1, 1]))]).unwrap();
    let mut encoder = TargetOrderedEncoder::new();
    encoder.fit_with_targets(&with_null, &y).unwrap();
    assert_eq!(encoder.categories()["city"], ["Oslo", "Rome"]);
}

#[test]
fn multi_target_and_multi_class_targets_are_refused() {
    let (x, _) = city_table();

    let two_targets =
        Table::new(vec![("a", Column::ints(&[0, 1, 0, 1, 0, 1])), ("b", Column::ints(&[1, 0, 1, 0, 1, 0]))]).unwrap();
    assert!(TargetOrderedEncoder::new().fit_with_targets(&x, &two_targets).is_err());

    // Three classes: the mean of class labels is meaningless.
    let three_classes = Table::new(vec![("target", Column::ints(&[0, 1, 2, 0, 1, 2]))]).unwrap();
    assert!(TargetOrderedEncoder::new().fit_with_targets(&x, &three_classes).is_err());

    let three_categories = Table::new(vec![(
        "target",
        Column::Categorical {
            codes: vec![Some(0), Some(1), Some(2), Some(0), Some(1), Some(2)],
            categories: vec!["a".to_string(), "b".to_string(), "c".to_string()],
        },
    )])
    .unwrap();
    assert!(TargetOrderedEncoder::new().fit_with_targets(&x, &three_categories).is_err());

    // A Float target is regression whatever its values.
    let continuous = Table::new(vec![("target", Column::floats(&[0.0, 1.0, 2.0, 0.5, 1.5, 2.5]))]).unwrap();
    assert!(TargetOrderedEncoder::new().fit_with_targets(&x, &continuous).is_ok());

    // Text cannot be a target at all.
    let text = Table::new(vec![("target", Column::texts(&["a", "b", "a", "b", "a", "b"]))]).unwrap();
    assert!(TargetOrderedEncoder::new().fit_with_targets(&x, &text).is_err());

    // A missing target value is refused, not silently skipped.
    let missing =
        Table::new(vec![("target", Column::Int(vec![Some(0), None, Some(0), Some(1), Some(1), Some(1)]))]).unwrap();
    assert!(TargetOrderedEncoder::new().fit_with_targets(&x, &missing).is_err());
}

#[test]
fn plain_fit_refuses_without_a_target() {
    let (x, _) = city_table();
    let error = TargetOrderedEncoder::new().fit(&x).unwrap_err();
    assert!(error.to_string().contains("fit_with_targets"), "{error}");
}

#[test]
fn parameters_are_reachable_by_name() {
    let mut encoder = TargetOrderedEncoder::new();
    encoder.set_param("n_folds", &ParamValue::Int(3)).unwrap();
    assert_eq!(encoder.n_folds(), 3);
    encoder.set_param("smoothing", &ParamValue::Float(2.5)).unwrap();
    assert_eq!(encoder.smoothing(), 2.5);
    encoder.set_param("smoothing", &ParamValue::Int(0)).unwrap();
    assert_eq!(encoder.smoothing(), 0.0);

    assert!(encoder.set_param("n_folds", &ParamValue::Int(1)).is_err(), "fewer than 2 folds is no split");
    assert!(encoder.set_param("n_folds", &ParamValue::Float(3.0)).is_err());
    assert!(encoder.set_param("smoothing", &ParamValue::Float(-1.0)).is_err());
    assert!(encoder.set_param("smoothing", &ParamValue::Float(f64::NAN)).is_err());
    assert!(encoder.set_param("no_such_param", &ParamValue::Int(1)).is_err());

    // A bad builder value fails at fit, not silently.
    let (x, y) = city_table();
    assert!(TargetOrderedEncoder::new().with_n_folds(1).fit_with_targets(&x, &y).is_err());
    assert!(TargetOrderedEncoder::new().with_smoothing(-1.0).fit_with_targets(&x, &y).is_err());
}

#[test]
fn regression_target_orders_by_mean() {
    let x = Table::new(vec![("city", Column::texts(&["A", "A", "B", "B", "C", "C"]))]).unwrap();
    let y = Table::new(vec![("price", Column::floats(&[1.0, 2.0, 10.0, 11.0, 5.0, 6.0]))]).unwrap();
    let mut encoder = TargetOrderedEncoder::new();
    encoder.fit_with_targets(&x, &y).unwrap();
    assert_eq!(encoder.categories()["city"], ["A", "C", "B"]);
    let encoded = encoder.transform(&x).unwrap();
    assert_eq!(encoded.column("city").unwrap(), &Column::floats(&[0.0, 0.0, 2.0, 2.0, 1.0, 1.0]));
}

#[test]
fn targets_route_through_chain_and_column_transformer() {
    // The encoder sits inside a Chain inside a ColumnTransformer, and
    // the targets still reach it.
    let (x, y) = city_table();
    let mut steps = Chain::new(vec![Box::new(ColumnTransformer::empty().with_branch(
        "cat",
        Chain::new(vec![Box::new(TargetOrderedEncoder::new())]),
        &["city", "pclass"],
    ))]);
    steps.fit_with_targets(&x, &y).unwrap();
    let encoded = steps.transform(&x).unwrap();
    assert_eq!(encoded.column("city").unwrap(), &Column::floats(&[0.0, 2.0, 0.0, 1.0, 2.0, 1.0]));
    assert_eq!(encoded.column("pclass").unwrap(), &Column::floats(&[0.0, 1.0, 0.0, 2.0, 1.0, 2.0]));
}

fn titanic() -> Table {
    Table::from_csv("examples/data/titanic.csv").unwrap()
}

fn encoder_pipeline() -> Pipeline {
    let steps = ColumnTransformer::empty().with_branch("num", StandardScaler::new(), &["age", "fare"]).with_branch(
        "cat",
        TargetOrderedEncoder::new(),
        &["pclass", "sex", "embarked"],
    );
    let forest = RandomForestSpec::new().n_trees(20).seed(1).build().unwrap();
    Pipeline::new(vec![Box::new(steps)], Box::new(forest))
}

fn titanic_spec() -> ModelSpec {
    ModelSpec::new(&["pclass", "sex", "age", "fare", "embarked"], &["survived"])
}

#[test]
fn pipeline_fits_and_predicts_with_the_encoder() {
    let table = titanic();
    let fitted = encoder_pipeline().fit(&ModelData::new(&table, titanic_spec()).unwrap()).unwrap();
    let predicted = fitted.predict(&table).unwrap();
    let survived = table.column("survived").unwrap();
    let actual: Vec<f64> = (0..table.num_rows()).map(|row| survived.get_f64(row).unwrap()).collect();
    let correct = predicted
        .rows()
        .into_iter()
        .zip(&actual)
        .filter(|(row, actual)| (row[0] - **actual).abs() < f64::EPSILON)
        .count();
    assert!(correct as f64 / actual.len() as f64 > 0.8, "training accuracy should clear 0.8");
}

#[test]
fn cross_validation_encodes_each_fold_from_its_training_rows() {
    let table = titanic();
    let data = ModelData::new(&table, titanic_spec()).unwrap();
    let folds = KFold::new(3).with_shuffle(1).splits(table.num_rows());
    let cv = cross_validate_pipeline(&encoder_pipeline(), &data, &folds, &*scorer("accuracy").unwrap()).unwrap();
    assert_eq!(cv.scores.len(), 3);
    assert!(cv.mean > 0.7, "mean accuracy {}", cv.mean);
}

#[test]
fn same_fit_twice_saves_byte_identical_files() {
    let table = titanic();
    let path = std::env::temp_dir().join("mlib_target_ordered_determinism.json");
    let second_path = std::env::temp_dir().join("mlib_target_ordered_determinism.second.json");
    let fitted = encoder_pipeline().fit(&ModelData::new(&table, titanic_spec()).unwrap()).unwrap();
    save(&fitted, &titanic_spec(), path.to_str().unwrap()).unwrap();
    let refitted = encoder_pipeline().fit(&ModelData::new(&table, titanic_spec()).unwrap()).unwrap();
    save(&refitted, &titanic_spec(), second_path.to_str().unwrap()).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), std::fs::read(&second_path).unwrap());

    // And the saved copy predicts what the fitted one predicts.
    let loaded = load(path.to_str().unwrap()).unwrap();
    assert_eq!(loaded.fitted.predict(&table).unwrap(), fitted.predict(&table).unwrap());

    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(second_path).unwrap();
}
