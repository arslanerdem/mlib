//! Native categorical splits: trees split on sets of categories.

use mlib::prelude::*;
use mlib::random::Rng;

/// Encoded data with one categorical feature "group" (values are codes)
/// and one numeric feature, with the given features marked.
fn categorical_data(codes: &[f64], y: Vec<f64>, n_categories: usize) -> EncodedData {
    let n = codes.len();
    let x = Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { codes[i] } else { (i % 7) as f64 });
    let y = Array2::from_shape_vec((n, 1), y).unwrap();
    let categories: Vec<String> = (0..n_categories).map(|i| format!("c{i}")).collect();
    let mut data = EncodedData::new(x, y).unwrap();
    data.features = vec![Feature::categorical("group", categories), Feature::numeric("size")];
    data
}

/// A single depth-1 tree as a forest: no bootstrap, every feature seen.
fn stump_regressor() -> ValidRandomForestSpec {
    RandomForestSpec::regressor()
        .n_trees(1)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .max_depth(Some(1))
        .min_samples_leaf(1)
        .build()
        .unwrap()
}

#[test]
fn a_categorical_split_finds_a_non_contiguous_group() {
    // Eight categories. The target is +5 for codes {1, 4, 6} and -5 for
    // the rest — no threshold on the codes can separate them, because
    // the two groups interleave. A split on a set of categories can.
    let high = [1.0, 4.0, 6.0];
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for _ in 0..25 {
        for code in 0..8 {
            codes.push(code as f64);
            y.push(if high.contains(&(code as f64)) { 5.0 } else { -5.0 });
        }
    }
    let data = categorical_data(&codes, y, 8);
    let fitted = stump_regressor().fit(&data).unwrap();
    let tree = fitted.tree(0);

    // The root splits on the categorical feature, by set.
    let (categories, _left, _right) = match tree.node(0) {
        Node::CategorySplit { feature, categories, left, right } => {
            assert_eq!(feature, 0);
            (categories.to_vec(), left, right)
        }
        other => panic!("expected a categorical split at the root, got {other:?}"),
    };
    // The left set is one side of the true grouping (the scan finds the
    // low-mean side first, but either side is the same split).
    let low: Vec<u32> = vec![0, 2, 3, 5, 7];
    let high_set: Vec<u32> = vec![1, 4, 6];
    assert!(categories == low || categories == high_set, "left set {categories:?} is not the true grouping");

    // Noiseless data: the depth-1 tree predicts exactly, which no
    // threshold split on the codes could do.
    let predictions = fitted.predict(&data).unwrap();
    assert_eq!(predictions, data.y);
}

#[test]
fn a_categorical_split_matches_brute_force() {
    // The ordered scan must find the same best split as trying every
    // subset of the categories. Checked on random data: the stump's
    // predictions must match the predictions of the best subset split,
    // computed by hand here.
    let mut rng = Rng::new(7, 0);
    let n_categories = 7;
    let means: Vec<f64> = (0..n_categories).map(|_| (rng.next_u64() % 11) as f64 - 5.0).collect();
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for _ in 0..40 {
        for (code, &mean) in means.iter().enumerate() {
            codes.push(code as f64);
            // A little noise, identical per row position so brute force
            // and tree see the same numbers.
            let noise = ((codes.len() * 13) % 5) as f64 * 0.1;
            y.push(mean + noise);
        }
    }
    let data = categorical_data(&codes, y.clone(), n_categories);
    let fitted = stump_regressor().fit(&data).unwrap();

    // Brute force: every non-empty proper subset, scored by the sum of
    // squared errors of the two sides' means.
    let sse = |in_left: &[bool]| -> f64 {
        let (mut left_sum, mut left_n, mut right_sum, mut right_n) = (0.0, 0usize, 0.0, 0usize);
        for (i, &code) in codes.iter().enumerate() {
            if in_left[code as usize] {
                left_sum += y[i];
                left_n += 1;
            } else {
                right_sum += y[i];
                right_n += 1;
            }
        }
        if left_n == 0 || right_n == 0 {
            return f64::INFINITY;
        }
        let (left_mean, right_mean) = (left_sum / left_n as f64, right_sum / right_n as f64);
        codes
            .iter()
            .enumerate()
            .map(|(i, &code)| {
                let mean = if in_left[code as usize] { left_mean } else { right_mean };
                (y[i] - mean) * (y[i] - mean)
            })
            .sum()
    };
    let mut best = f64::INFINITY;
    for mask in 1..(1usize << n_categories) - 1 {
        let in_left: Vec<bool> = (0..n_categories).map(|c| mask >> c & 1 == 1).collect();
        best = best.min(sse(&in_left));
    }

    let predictions = fitted.predict(&data).unwrap();
    let tree_sse: f64 = predictions.iter().zip(&y).map(|(p, t)| (p - t) * (p - t)).sum();
    assert!(
        (tree_sse - best).abs() < 1e-6 * best.max(1.0),
        "tree SSE {tree_sse} does not match the brute-force best {best}"
    );
}

#[test]
fn categorical_fits_are_byte_identical_on_any_core_count() {
    // A categorical feature among numeric ones, fitted as a forest and
    // as boosting, on 1 and on 4 threads: the saved model must be
    // byte-identical either way.
    let mut rng = Rng::new(3, 0);
    let n = 6_000;
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for i in 0..n {
        let code = (rng.next_u64() % 9) as f64;
        codes.push(code);
        y.push(if code == 2.0 || code == 5.0 || i % 11 == 0 { 1.0 } else { 0.0 });
    }
    let data = categorical_data(&codes, y, 9);

    let forest = RandomForestSpec::new().n_trees(8).seed(5).build().unwrap();
    let boosting = GradientBoostingSpec::new().n_rounds(8).build().unwrap();
    let saved_forest = |threads: usize| {
        let fitted = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| forest.fit(&data).unwrap());
        serde_json::to_string(&fitted).unwrap()
    };
    let saved_boosting = |threads: usize| {
        let fitted = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| boosting.fit(&data).unwrap());
        serde_json::to_string(&fitted).unwrap()
    };
    assert_eq!(saved_forest(1), saved_forest(4));
    assert_eq!(saved_boosting(1), saved_boosting(4));
}

#[test]
fn a_model_with_categorical_splits_survives_save_and_load() {
    let table = Table::from_csv("examples/data/titanic.csv")
        .unwrap()
        .drop_nulls(&["embarked"])
        .unwrap()
        .with_categorical(&["sex", "embarked"])
        .unwrap();
    let spec = ModelSpec::new(&["pclass", "sex", "age", "fare", "embarked"], &["survived"]);
    let forest = RandomForestSpec::new().n_trees(5).max_depth(Some(4)).seed(1).build().unwrap();
    let fitted = Pipeline::new(vec![], Box::new(forest)).fit(&ModelData::new(&table, spec.clone()).unwrap()).unwrap();

    // At least one tree splits on a set of categories.
    let json = serde_json::to_string(&fitted).unwrap();
    assert!(json.contains("\"category_sets\""), "the fit should split on categories somewhere");

    let path = std::env::temp_dir().join("mlib-categorical-round-trip.json");
    save(&fitted, &spec, path.to_str().unwrap()).unwrap();
    let loaded = load(path.to_str().unwrap()).unwrap();
    assert_eq!(loaded.format_version, mlib::FORMAT_VERSION);
    assert_eq!(loaded.fitted.predict(&table).unwrap(), fitted.predict(&table).unwrap());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn max_categories_refuses_too_many_categories() {
    // 300 categories: above the default cap of 256.
    let codes: Vec<f64> = (0..600).map(|i| (i % 300) as f64).collect();
    let y: Vec<f64> = (0..600).map(|i| (i % 2) as f64).collect();
    let data = categorical_data(&codes, y.clone(), 300);
    let forest = RandomForestSpec::new().n_trees(2).build().unwrap();
    let error = forest.fit(&data).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("'group'"), "the error names the feature: {message}");
    assert!(message.contains("300"), "the error names the count: {message}");
    assert!(message.contains("encoder") || message.contains("Encoder"), "the error names the remedy: {message}");

    // A tighter cap refuses sooner; raising it to the count fits.
    let codes: Vec<f64> = (0..400).map(|i| (i % 100) as f64).collect();
    let y: Vec<f64> = (0..400).map(|i| (i % 2) as f64).collect();
    let data = categorical_data(&codes, y, 100);
    let capped = RandomForestSpec::new().n_trees(2).max_categories(64).build().unwrap();
    assert!(capped.fit(&data).is_err());
    let raised = RandomForestSpec::new().n_trees(2).max_categories(100).build().unwrap();
    assert!(raised.fit(&data).is_ok());
}

#[test]
fn missing_values_in_a_categorical_column() {
    // Two categories; the class is the code. Rows with a missing value
    // are all class 0, so the split should send missing values to the
    // code-0 side.
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for _ in 0..20 {
        codes.push(0.0);
        y.push(0.0);
        codes.push(1.0);
        y.push(1.0);
        codes.push(f64::NAN);
        y.push(0.0);
    }
    let data = categorical_data(&codes, y, 2);
    let spec = RandomForestSpec::new()
        .n_trees(1)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .max_depth(Some(1))
        .min_samples_leaf(1)
        .build()
        .unwrap();
    let fitted = spec.fit(&data).unwrap();
    let tree = fitted.tree(0);
    assert!(matches!(tree.node(0), Node::CategorySplit { .. }));
    assert!(tree.missing_goes_left(0), "missing rows are class 0, like code 0");
    assert_eq!(tree.predict_row(&[f64::NAN, 0.0]), tree.predict_row(&[0.0, 0.0]));
    assert_ne!(tree.predict_row(&[f64::NAN, 0.0]), tree.predict_row(&[1.0, 0.0]));
}

#[test]
fn hand_built_categorical_data_is_validated() {
    let forest = RandomForestSpec::new().n_trees(2).build().unwrap();
    // A fractional code is not a category.
    let data = categorical_data(&[0.0, 2.5, 1.0, 0.0], vec![0.0, 1.0, 1.0, 0.0], 3);
    assert!(forest.fit(&data).is_err());
    // A code beyond the category list is not a category.
    let data = categorical_data(&[0.0, 7.0, 1.0, 0.0], vec![0.0, 1.0, 1.0, 0.0], 3);
    assert!(forest.fit(&data).is_err());
    // A negative code is not a category.
    let data = categorical_data(&[0.0, -1.0, 1.0, 0.0], vec![0.0, 1.0, 1.0, 0.0], 3);
    assert!(forest.fit(&data).is_err());
}

#[test]
fn the_linear_model_refuses_categorical_features() {
    let data = categorical_data(&[0.0, 1.0, 2.0, 1.0, 0.0, 2.0], vec![0.0, 1.0, 1.0, 1.0, 0.0, 1.0], 3);
    let linear = LinearModelSpec::new().build().unwrap();
    let error = linear.fit(&data).unwrap_err();
    assert!(error.to_string().contains("category codes"), "{error}");
}

/// Encoded data with one categorical feature "group" and one numeric
/// feature, with several target columns.
fn categorical_data_multi(codes: &[f64], y: Array2<f64>, n_categories: usize) -> EncodedData {
    let n = codes.len();
    let x = Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { codes[i] } else { (i % 7) as f64 });
    let categories: Vec<String> = (0..n_categories).map(|i| format!("c{i}")).collect();
    let mut data = EncodedData::new(x, y).unwrap();
    data.features = vec![Feature::categorical("group", categories), Feature::numeric("size")];
    data
}

/// A single depth-1 tree as a classifier: no bootstrap, every feature seen.
fn stump_classifier() -> ValidRandomForestSpec {
    RandomForestSpec::new()
        .n_trees(1)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .max_depth(Some(1))
        .min_samples_leaf(1)
        .build()
        .unwrap()
}

#[test]
fn a_multi_class_categorical_split_matches_the_best_ordering() {
    // Three classes, eight categories. Class 2 is concentrated in
    // categories {2, 5} (rate 0.6 each, against 0.2 or less
    // elsewhere), so the best split isolates that pair. In class 0's
    // ordering the pair sits in the middle — neither a prefix nor a
    // suffix — so a search that only tried class 0's ordering would
    // miss it. Trying one ordering per class (one-vs-rest) finds it.
    //
    // Per category: rows of class 0, class 1, class 2.
    let counts: [[usize; 3]; 8] =
        [[26, 8, 6], [8, 26, 6], [8, 8, 24], [20, 12, 8], [12, 20, 8], [10, 6, 24], [14, 13, 13], [13, 14, 13]];
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for (code, per_class) in counts.iter().enumerate() {
        for (class, &n) in per_class.iter().enumerate() {
            for _ in 0..n {
                codes.push(code as f64);
                y.push(class as f64);
            }
        }
    }
    let data = categorical_data(&codes, y.clone(), 8);
    let fitted = stump_classifier().fit(&data).unwrap();
    let tree = fitted.tree(0);
    let chosen: Vec<u32> = match tree.node(0) {
        Node::CategorySplit { feature, categories, .. } => {
            assert_eq!(feature, 0);
            categories.to_vec()
        }
        other => panic!("expected a categorical split at the root, got {other:?}"),
    };

    // The score of a split on a set of categories, computed from the
    // raw rows: sum over classes of S^2/W on each side (the
    // multi-channel score the histogram maximises).
    let score_of = |in_left: &[bool]| -> f64 {
        let (mut left, mut right) = ([0.0f64; 3], [0.0f64; 3]);
        for (i, &code) in codes.iter().enumerate() {
            let side = if in_left[code as usize] { &mut left } else { &mut right };
            side[y[i] as usize] += 1.0;
        }
        let side_score = |sums: [f64; 3]| {
            let w: f64 = sums.iter().sum();
            if w == 0.0 {
                0.0
            } else {
                sums.iter().map(|s| s * s).sum::<f64>() / w
            }
        };
        side_score(left) + side_score(right)
    };
    let chosen_set: Vec<bool> = (0..8).map(|c| chosen.contains(&(c as u32))).collect();
    let tree_score = score_of(&chosen_set);

    // The best cut along one class's ordering (rate, then category).
    let best_along = |channel: usize| -> f64 {
        let mut order: Vec<usize> = (0..8).collect();
        let rate = |c: usize| counts[c][channel] as f64 / counts[c].iter().sum::<usize>() as f64;
        order.sort_by(|&a, &b| rate(a).total_cmp(&rate(b)).then(a.cmp(&b)));
        let mut in_left = vec![false; 8];
        let mut best = f64::NEG_INFINITY;
        for &c in &order[..7] {
            in_left[c] = true;
            best = best.max(score_of(&in_left));
        }
        best
    };
    let best_ordering = (0..3).map(best_along).fold(f64::NEG_INFINITY, f64::max);
    // Brute force over every subset: the ceiling no ordering can beat.
    let brute_force = (1..(1usize << 8) - 1)
        .map(|mask| score_of(&(0..8).map(|c| mask >> c & 1 == 1).collect::<Vec<_>>()))
        .fold(f64::NEG_INFINITY, f64::max);

    assert!(
        (tree_score - best_ordering).abs() < 1e-9 * best_ordering,
        "tree score {tree_score} is not the best ordering's {best_ordering}"
    );
    assert!(
        best_ordering > best_along(0) + 1.0,
        "the data must punish a single ordering: best {best_ordering}, class 0 alone {}",
        best_along(0)
    );
    assert!(tree_score <= brute_force + 1e-9, "tree score {tree_score} above brute force {brute_force}");

    // Boosting's trees are single-output, so multi-class categorical
    // data was always accepted there; it still is.
    let boosting = GradientBoostingSpec::new().n_rounds(3).build().unwrap();
    assert!(boosting.fit(&data).is_ok());
}

#[test]
fn a_multi_class_forest_separates_interleaved_categories() {
    // Nine categories, class = code mod 3: the classes interleave in
    // code order, so no threshold split separates them. A depth-2
    // tree splitting on category sets does: one split isolates one
    // class's categories, the next isolates another's.
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for _ in 0..30 {
        for code in 0..9 {
            codes.push(code as f64);
            y.push((code % 3) as f64);
        }
    }
    let data = categorical_data(&codes, y, 9);
    let spec = RandomForestSpec::new()
        .n_trees(1)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .max_depth(Some(2))
        .min_samples_leaf(1)
        .build()
        .unwrap();
    let fitted = spec.fit(&data).unwrap();
    assert!(matches!(fitted.tree(0).node(0), Node::CategorySplit { .. }));
    assert_eq!(fitted.predict(&data).unwrap(), data.y, "noiseless data must be predicted exactly");
}

#[test]
fn multi_target_forests_split_on_categories() {
    // Two regression targets with different category groupings: the
    // first is high for {1, 4, 6}, the second for {0, 2}. One tree
    // must serve both; depth 3 is enough to separate both groupings.
    let mut codes = Vec::new();
    let mut rows = Vec::new();
    for _ in 0..25 {
        for code in 0..8 {
            codes.push(code as f64);
            rows.push([
                if [1, 4, 6].contains(&code) { 5.0 } else { -5.0 },
                if [0, 2].contains(&code) { 3.0 } else { -3.0 },
            ]);
        }
    }
    let y = Array2::from_shape_vec((rows.len(), 2), rows.concat()).unwrap();
    let data = categorical_data_multi(&codes, y, 8);
    let spec = RandomForestSpec::regressor()
        .n_trees(1)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .max_depth(Some(3))
        .min_samples_leaf(1)
        .build()
        .unwrap();
    let fitted = spec.fit(&data).unwrap();
    // Multi-target values are standardised inside the fit, so the
    // round trip back is exact only to floating-point noise.
    let predictions = fitted.predict(&data).unwrap();
    let worst = predictions.iter().zip(data.y.iter()).map(|(p, t)| (p - t).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-9, "noiseless data must be predicted (near-)exactly, worst error {worst}");

    // Two class targets: one binary, one with three classes, both
    // following the category. Each category has one (binary, ternary)
    // pair, so a deep enough tree separates them all.
    let mut codes = Vec::new();
    let mut rows = Vec::new();
    for _ in 0..20 {
        for code in 0..9 {
            codes.push(code as f64);
            rows.push([(code % 2) as f64, (code % 3) as f64]);
        }
    }
    let y = Array2::from_shape_vec((rows.len(), 2), rows.concat()).unwrap();
    let data = categorical_data_multi(&codes, y, 9);
    let spec = RandomForestSpec::new()
        .n_trees(1)
        .bootstrap(false)
        .max_features(MaxFeatures::All)
        .max_depth(Some(4))
        .min_samples_leaf(1)
        .build()
        .unwrap();
    let fitted = spec.fit(&data).unwrap();
    assert_eq!(fitted.predict(&data).unwrap(), data.y, "noiseless data must be predicted exactly");
}

#[test]
fn multi_class_categorical_fits_are_byte_identical_on_any_core_count() {
    // Three classes and a categorical feature: the one-vs-rest
    // orderings are tried in a fixed channel order, so the saved
    // model must not depend on the number of threads.
    let mut rng = Rng::new(11, 0);
    let n = 6_000;
    let mut codes = Vec::new();
    let mut y = Vec::new();
    for _ in 0..n {
        let code = (rng.next_u64() % 10) as f64;
        codes.push(code);
        y.push(((code as u64 * 7 + rng.next_u64() % 3) % 3) as f64);
    }
    let data = categorical_data(&codes, y, 10);
    let forest = RandomForestSpec::new().n_trees(8).seed(5).build().unwrap();
    let saved = |threads: usize| {
        let fitted = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| forest.fit(&data).unwrap());
        serde_json::to_string(&fitted).unwrap()
    };
    assert_eq!(saved(1), saved(4));
}

#[test]
fn a_multi_class_model_with_categorical_splits_survives_save_and_load() {
    // Three classes following the city, no encoder: the fitted
    // pipeline saves, loads, and predicts the same.
    let cities = ["Oslo", "Rome", "Lima", "Quito", "Oslo", "Rome", "Lima", "Quito"];
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..30 {
        for (i, city) in cities.iter().enumerate() {
            rows.push(*city);
            labels.push((i % 3) as i64);
        }
    }
    let table = Table::new(vec![("city", Column::texts(&rows)), ("label", Column::ints(&labels))])
        .unwrap()
        .with_categorical(&["city"])
        .unwrap();
    let spec = ModelSpec::new(&["city"], &["label"]);
    let forest = RandomForestSpec::new().n_trees(5).max_depth(Some(4)).seed(1).build().unwrap();
    let fitted = Pipeline::new(vec![], Box::new(forest)).fit(&ModelData::new(&table, spec.clone()).unwrap()).unwrap();

    let json = serde_json::to_string(&fitted).unwrap();
    assert!(json.contains("\"category_sets\""), "the fit should split on categories somewhere");

    let path = std::env::temp_dir().join("mlib-categorical-multi-class-round-trip.json");
    save(&fitted, &spec, path.to_str().unwrap()).unwrap();
    let loaded = load(path.to_str().unwrap()).unwrap();
    assert_eq!(loaded.format_version, mlib::FORMAT_VERSION);
    assert_eq!(loaded.fitted.predict(&table).unwrap(), fitted.predict(&table).unwrap());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_pipeline_splits_on_categories_without_an_encoder() {
    // The class follows the city; no encoder step is needed — the
    // forest takes the Categorical column as it is.
    let cities = ["Oslo", "Rome", "Lima", "Oslo", "Rome", "Lima"];
    let mut rows = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..30 {
        for (i, city) in cities.iter().enumerate() {
            rows.push(*city);
            labels.push(if i % 3 == 0 { 1i64 } else { 0 });
        }
    }
    let table = Table::new(vec![("city", Column::texts(&rows)), ("label", Column::ints(&labels))])
        .unwrap()
        .with_categorical(&["city"])
        .unwrap();
    let spec = ModelSpec::new(&["city"], &["label"]);
    let forest = RandomForestSpec::new().n_trees(5).seed(2).build().unwrap();
    let fitted = Pipeline::new(vec![], Box::new(forest)).fit(&ModelData::new(&table, spec.clone()).unwrap()).unwrap();
    assert!(fitted.score(&ModelData::new(&table, spec).unwrap()).unwrap() > 0.95);

    // The same cities, with the dictionary in a different order, and
    // one city never seen at fit time: predictions follow the names,
    // and the unseen city is treated as missing.
    let shuffled = Table::new(vec![
        (
            "city",
            Column::Categorical {
                codes: vec![Some(2), Some(0), Some(1), Some(3), None],
                categories: vec!["Rome".into(), "Lima".into(), "Oslo".into(), "Paris".into()],
            },
        ),
        ("label", Column::ints(&[1, 0, 0, 0, 0])),
    ])
    .unwrap();
    let predictions = fitted.predict(&shuffled).unwrap();
    assert_eq!(predictions[[0, 0]], 1.0, "Oslo is class 1 whatever its code");
    assert_eq!(predictions[[1, 0]], 0.0, "Rome is class 0 whatever its code");
    assert_eq!(predictions[[2, 0]], 0.0, "Lima is class 0 whatever its code");
    assert_eq!(predictions[[3, 0]], predictions[[4, 0]], "an unseen city predicts like a missing one");
}

#[test]
fn a_numeric_model_is_saved_without_category_sets() {
    // A purely numeric fit is saved exactly as before categorical
    // splits existed: no category_sets anywhere in the file.
    let x = Array2::from_shape_fn((40, 2), |(i, j)| (i * (j + 1)) as f64);
    let y = Array2::from_shape_fn((40, 1), |(i, _)| (i % 2) as f64);
    let data = EncodedData::new(x, y).unwrap();
    let fitted = RandomForestSpec::new().n_trees(3).build().unwrap().fit(&data).unwrap();
    let json = serde_json::to_string(&fitted).unwrap();
    assert!(!json.contains("category_sets"), "a numeric model must not gain new fields");
}
