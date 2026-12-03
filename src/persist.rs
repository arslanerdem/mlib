//! Saving and loading fitted pipelines.
//!
//! The saved file is one self-describing JSON object: the fitted steps,
//! the fitted model, the column spec, the input schema and the versions —
//! never a bare weight blob. Loading runs no code from the file.
//!
//! **The promise:** a file saved by any release loads, and predicts
//! the same, in every later release. To keep it:
//!
//! - a field added to anything that is saved gets `#[serde(default)]`,
//!   so older files without it still load;
//! - saved fields and types are not renamed or removed (a type's name is
//!   written into the file);
//! - `tests/saved_models.rs` loads a file from every past release.
//!
//! A change that an older release would misread rather than refuse
//! raises `FORMAT_VERSION`: this release writes 2 (categorical
//! splits arrived, and a 0.1.x release would silently read one as a
//! threshold split) and reads 1 and 2. A file from a *newer* layout
//! is refused with `Error::UnsupportedVersion` rather than misread.

use crate::error::{Error, Result};
use crate::pipeline::FittedPipeline;
use crate::spec::ModelSpec;
use crate::table::Schema;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Write};

/// The layout this release writes. It reads this layout and every older
/// one. Raised only when a change cannot keep older files loading —
/// or would let an older release misread a newer file.
pub const FORMAT_VERSION: u32 = 2;

/// Everything a saved file holds, as [`load`] returns it.
#[derive(Debug, Serialize, Deserialize)]
pub struct SavedModel {
    /// The layout the file was written in.
    pub format_version: u32,
    /// The mlib release that wrote the file, such as "0.1.0".
    pub library_version: String,
    /// Which columns were x's, y's and roles.
    pub spec: ModelSpec,
    /// The input (x) schema at fit time.
    pub schema: Schema,
    /// The fitted transformers and the fitted model.
    pub fitted: FittedPipeline,
}

/// `SavedModel` with borrowed fields, so saving does not copy the model.
/// The field names and order must match `SavedModel`.
#[derive(Serialize)]
struct SavedModelRef<'a> {
    format_version: u32,
    library_version: &'a str,
    spec: &'a ModelSpec,
    schema: &'a Schema,
    fitted: &'a FittedPipeline,
}

/// Just the version field, readable from any format version.
#[derive(Deserialize)]
struct VersionHeader {
    format_version: u32,
}

/// Save a fitted pipeline to a JSON file.
///
/// ```
/// use mlib::prelude::*;
///
/// let ages: Vec<f64> = (0..40).map(|row| 20.0 + row as f64).collect();
/// let churned: Vec<i64> = (0..40).map(|row| (row >= 20) as i64).collect();
/// let table = Table::new(vec![("age", Column::floats(&ages)), ("churned", Column::ints(&churned))])?;
/// let spec = ModelSpec::new(&["age"], &["churned"]);
/// let data = ModelData::new(&table, spec.clone())?;
/// let forest = RandomForestSpec::default().n_trees(10).build()?;
/// let fitted = Pipeline::new(vec![], Box::new(forest)).fit(&data)?;
///
/// let path = std::env::temp_dir().join("mlib-doc-example-model.json");
/// let path = path.to_str().unwrap();
/// save(&fitted, &spec, path)?;
///
/// // Later, perhaps in another program:
/// let saved = load(path)?;
/// assert_eq!(saved.spec, spec);
/// assert_eq!(saved.format_version, mlib::FORMAT_VERSION);
/// assert_eq!(saved.fitted.predict(&table)?, fitted.predict(&table)?);
/// # std::fs::remove_file(path)?;
/// # Ok::<(), Error>(())
/// ```
pub fn save(pipeline: &FittedPipeline, spec: &ModelSpec, path: &str) -> Result<()> {
    let saved = SavedModelRef {
        format_version: FORMAT_VERSION,
        library_version: env!("CARGO_PKG_VERSION"),
        spec,
        schema: pipeline.schema(),
        fitted: pipeline,
    };
    let mut writer = BufWriter::new(File::create(path)?);
    serde_json::to_writer(&mut writer, &saved)?;
    writer.flush()?;
    Ok(())
}

/// Load a saved pipeline. A file written by a newer layout than this
/// release knows is rejected with `Error::UnsupportedVersion`.
///
/// ```no_run
/// use mlib::prelude::*;
///
/// let saved = load("model.json")?;
/// println!("saved by mlib {}; predicts {:?}", saved.library_version, saved.spec.y_columns);
///
/// let new_rows = Table::from_csv("new_rows.csv")?;
/// let predictions = saved.fitted.predict(&new_rows)?;
/// # Ok::<(), Error>(())
/// ```
pub fn load(path: &str) -> Result<SavedModel> {
    let bytes = std::fs::read(path)?;
    // Check the version first: a newer layout may not even parse as ours.
    let header: VersionHeader = serde_json::from_slice(&bytes)?;
    if header.format_version == 0 || header.format_version > FORMAT_VERSION {
        return Err(Error::UnsupportedVersion { version: header.format_version, max_supported: FORMAT_VERSION });
    }
    Ok(serde_json::from_slice(&bytes)?)
}
