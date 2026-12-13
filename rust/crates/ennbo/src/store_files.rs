use std::path::Path;

use ennbo_bpann::{bpann_read_json, bpann_write_json};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::error::ENNError;

pub(crate) const STORE_IDENTITY_FILE: &str = "store_identity.json";
pub(crate) const ORIGINAL_OUTPUTS_FILE: &str = "original_outputs.bin";
pub(crate) const Y_MOMENTS_FILE: &str = "y_moments.json";
pub(crate) const METRIC_STATE_FILE: &str = "metric_state.json";
pub(crate) const RESERVOIR_STATE_FILE: &str = "metric_reservoir.json";
pub(crate) const RESERVOIR_ROWS_FILE: &str = "metric_reservoir_rows.bin";
pub(crate) const RESERVOIR_LIVE_FILE: &str = "metric_reservoir_live.bin";

const ENNBO_STORE_FILES: &[&str] = &[
    ORIGINAL_OUTPUTS_FILE,
    Y_MOMENTS_FILE,
    METRIC_STATE_FILE,
    RESERVOIR_STATE_FILE,
    RESERVOIR_ROWS_FILE,
    RESERVOIR_LIVE_FILE,
    STORE_IDENTITY_FILE,
];

pub(crate) fn remove_store(work_dir: &Path) -> Result<(), ENNError> {
    ennbo_bpann::bpann_remove_store(work_dir)
        .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
    for name in ENNBO_STORE_FILES {
        match std::fs::remove_file(work_dir.join(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(ENNError::InvalidParameter(format!("remove {name}: {e}")));
            }
            _ => {}
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub(crate) struct Generation {
    #[serde(default)]
    generation: u64,
}

impl Generation {
    pub(crate) fn fresh() -> Self {
        Self { generation: rand::random::<u64>().max(1) }
    }
}

pub(crate) fn store_generation(work_dir: &Path) -> Generation {
    bpann_read_json::<Generation>(&work_dir.join(STORE_IDENTITY_FILE)).ok().flatten().unwrap_or_default()
}

#[derive(Serialize, Deserialize)]
struct Stamped<T> {
    #[serde(flatten)]
    stamp: Generation,
    #[serde(flatten)]
    body: T,
}

fn file_error(e: ennbo_bpann::BpannError) -> ENNError {
    ENNError::InvalidParameter(e.to_string())
}

pub(crate) fn write_sidecar<T: Serialize>(work_dir: &Path, name: &str, body: &T) -> Result<(), ENNError> {
    let stamped = Stamped { stamp: store_generation(work_dir), body };
    bpann_write_json(&work_dir.join(name), &stamped).map_err(file_error)
}

pub(crate) fn read_sidecar<T: DeserializeOwned>(work_dir: &Path, name: &str) -> Result<Option<T>, ENNError> {
    let saved: Option<Stamped<T>> = bpann_read_json(&work_dir.join(name)).map_err(file_error)?;
    let stamp = store_generation(work_dir);
    Ok(saved.filter(|s| s.stamp == stamp).map(|s| s.body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::EnnLayout;
    use crate::model::EpistemicNearestNeighbors;
    use ndarray::{array, Array2};
    use tempfile::TempDir;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Note {
        rows: usize,
    }

    fn record_identity(dir: &Path) {
        bpann_write_json(&dir.join(STORE_IDENTITY_FILE), &Generation::fresh()).unwrap();
    }

    #[test]
    fn a_sidecar_is_read_back_only_by_the_store_that_wrote_it() {
        let dir = TempDir::new().unwrap();
        record_identity(dir.path());
        write_sidecar(dir.path(), "note.json", &Note { rows: 3 }).unwrap();
        assert_eq!(read_sidecar(dir.path(), "note.json").unwrap(), Some(Note { rows: 3 }));
        record_identity(dir.path());
        assert_eq!(read_sidecar::<Note>(dir.path(), "note.json").unwrap(), None);
        assert_eq!(read_sidecar::<Note>(dir.path(), "absent.json").unwrap(), None);
    }

    #[test]
    fn sidecars_and_identities_written_before_generations_existed_still_match() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("note.json"), r#"{"rows":4}"#).unwrap();
        assert_eq!(read_sidecar(dir.path(), "note.json").unwrap(), Some(Note { rows: 4 }));
        record_identity(dir.path());
        assert_eq!(read_sidecar::<Note>(dir.path(), "note.json").unwrap(), None);
    }

    fn rows(n: usize, d: usize, offset: f64) -> (Array2<f64>, Array2<f64>) {
        let x = Array2::from_shape_fn((n, d), |(i, j)| ((i * 7 + j * 3) % 101) as f64 * 0.01);
        let y = Array2::from_shape_fn((n, 1), |(i, _)| offset + ((i * 13) % 97) as f64 * 0.01);
        (x, y)
    }

    fn build_full_store(dir: &Path, n: usize, d: usize, offset: f64) -> EpistemicNearestNeighbors {
        let (x, y) = rows(n, d, offset);
        let layout = EnnLayout::new(dir, true).unwrap();
        let bounds = Some(array![[f64::NEG_INFINITY, 1e6]]);
        EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, bounds).unwrap()
    }

    #[test]
    fn removing_a_store_with_every_feature_on_leaves_the_directory_empty() {
        let dir = TempDir::new().unwrap();
        let model = build_full_store(dir.path(), 300, 257, 100.0);
        model.persist_index_to_disk().unwrap();
        drop(model);
        let left = || -> Vec<String> {
            let names = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap());
            names.filter(|f| f != "store.lock").collect()
        };
        let before = left();
        for name in [Y_MOMENTS_FILE, STORE_IDENTITY_FILE, ORIGINAL_OUTPUTS_FILE, METRIC_STATE_FILE, RESERVOIR_LIVE_FILE] {
            assert!(before.iter().any(|f| f == name), "{name} missing from {before:?}");
        }
        remove_store(dir.path()).unwrap();
        assert!(left().is_empty(), "left behind: {:?}", left());
        assert!(dir.path().join("store.lock").exists());
    }

    #[test]
    fn a_new_store_in_a_reused_directory_reopens_with_its_own_moments() {
        let dir = TempDir::new().unwrap();
        drop(build_full_store(dir.path(), 300, 2, 100.0));
        remove_store(dir.path()).unwrap();
        let layout = EnnLayout::new(dir.path(), false).unwrap();
        let mut b = EpistemicNearestNeighbors::new_empty(2, 1, layout, None).unwrap();
        let (x, y) = rows(500, 2, 0.0);
        b.add(&x.view(), &y.view(), None).unwrap();
        let live = b.y_scale().clone();
        drop(b);
        let reopened = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        assert!((reopened.y_scale()[0] - live[0]).abs() <= 1e-9 * live[0], "{} vs {}", reopened.y_scale()[0], live[0]);
    }

    #[test]
    fn a_stale_sidecar_from_an_earlier_store_is_ignored_even_if_not_removed() {
        let dir = TempDir::new().unwrap();
        drop(build_full_store(dir.path(), 300, 2, 100.0));
        let stale = std::fs::read(dir.path().join(Y_MOMENTS_FILE)).unwrap();
        remove_store(dir.path()).unwrap();
        let layout = EnnLayout::new(dir.path(), false).unwrap();
        let mut b = EpistemicNearestNeighbors::new_empty(2, 1, layout, None).unwrap();
        let (x, y) = rows(500, 2, 0.0);
        b.add(&x.view(), &y.view(), None).unwrap();
        let live = b.y_scale().clone();
        drop(b);
        std::fs::write(dir.path().join(Y_MOMENTS_FILE), stale).unwrap();
        let reopened = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        assert!((reopened.y_scale()[0] - live[0]).abs() <= 1e-9 * live[0]);
    }
}
