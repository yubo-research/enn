use std::path::{Path, PathBuf};

use ennbo_bpann::{bpann_read_json, bpann_write_json};
use serde::{Deserialize, Serialize};

use crate::error::ENNError;
use crate::store_files::{remove_store, Generation, STORE_IDENTITY_FILE};
use crate::layout::EnnLayout;
use crate::likelihood::Likelihood;

const STORE_METADATA_FILE: &str = "metadata.json";
pub(crate) const STORE_VERSION: u32 = 2;
const REVISED_STORE_VERSION: u32 = 3;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct StoreIdentity {
    pub(crate) num_dim: usize,
    pub(crate) num_metrics: usize,
    weighting: bool,
    pub(crate) tied_dims: Vec<Vec<usize>>,
    #[serde(default)]
    pub(crate) families: Vec<Likelihood>,
    #[serde(default = "committed_by_default")]
    committed: bool,
    #[serde(flatten)]
    generation: Generation,
    #[serde(default)]
    version: u32,
}

fn committed_by_default() -> bool {
    true
}


pub(crate) fn holds_committed_store(work_dir: &Path) -> Result<bool, ENNError> {
    let identity = bpann_read_json::<StoreIdentity>(&work_dir.join(STORE_IDENTITY_FILE));
    Ok(identity.map_err(ENNError::from)?.is_some_and(|i| i.committed))
}

fn already_holds_store(work_dir: &Path) -> ENNError {
    ENNError::InvalidParameter(format!(
        "work_dir {} already holds a store; reopen it with EpistemicNearestNeighbors.open",
        work_dir.display()
    ))
}

pub(crate) fn claim_store_dir(work_dir: &Path) -> Result<(), ENNError> {
    if work_dir.join(STORE_IDENTITY_FILE).exists() {
        if holds_committed_store(work_dir)? {
            return Err(already_holds_store(work_dir));
        }
        return remove_store(work_dir);
    }
    if work_dir.join(STORE_METADATA_FILE).exists() {
        return Err(already_holds_store(work_dir));
    }
    Ok(())
}

impl StoreIdentity {
    pub(crate) fn of(
        layout: &EnnLayout,
        shape: (usize, usize),
        tied_dims: &[Vec<usize>],
        families: &[Likelihood],
    ) -> Self {
        Self {
            num_dim: shape.0,
            num_metrics: shape.1,
            weighting: layout.weighting(),
            tied_dims: tied_dims.to_vec(),
            families: families.to_vec(),
            committed: false,
            generation: Generation::fresh(),
            version: STORE_VERSION,
        }
    }

    pub(crate) fn load(work_dir: &Path) -> Result<Self, ENNError> {
        let identity = bpann_read_json::<Self>(&work_dir.join(STORE_IDENTITY_FILE))
            .map_err(ENNError::from)?
            .ok_or_else(|| {
                ENNError::InvalidParameter(format!(
                    "work_dir {} has no {STORE_IDENTITY_FILE}, so it holds no store to open",
                    work_dir.display()
                ))
            })?;
        if !identity.committed {
            return Err(ENNError::InvalidParameter(format!(
                "work_dir {} holds a store whose creation never finished; create it again",
                work_dir.display()
            )));
        }
        if ![STORE_VERSION, REVISED_STORE_VERSION].contains(&identity.version) {
            return Err(ENNError::InvalidParameter(format!(
                "work_dir {} holds a store in format version {}, but this build reads only \
                 version {STORE_VERSION} or version {REVISED_STORE_VERSION} (per-metric likelihood families); rebuild the store",
                work_dir.display(),
                identity.version
            )));
        }
        Ok(identity)
    }

    pub(crate) fn layout(&self, work_dir: PathBuf) -> Result<EnnLayout, ENNError> {
        EnnLayout::of_stored_rows(work_dir, self.weighting)
    }

    pub(crate) fn record(&self, work_dir: &Path) -> Result<(), ENNError> {
        std::fs::create_dir_all(work_dir).map_err(|e| ENNError::io(work_dir.display(), e))?;
        bpann_write_json(&work_dir.join(STORE_IDENTITY_FILE), self).map_err(ENNError::from)
    }

    pub(crate) fn mark_revised(work_dir: &Path) -> Result<(), ENNError> {
        let mut identity = Self::load(work_dir)?;
        identity.version = REVISED_STORE_VERSION;
        identity.record(work_dir)
    }

    pub(crate) fn commit(mut self, work_dir: &Path) -> Result<(), ENNError> {
        self.committed = true;
        self.record(work_dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn identity_round_trips_every_setting_including_open_bounds() {
        let dir = TempDir::new().unwrap();
        let layout = EnnLayout::new(dir.path(), true).unwrap();
        let families = vec![Likelihood::censored(0.0, f64::INFINITY).unwrap(), Likelihood::Poisson];
        let recorded = StoreIdentity::of(&layout, (3, 2), &[vec![0, 1]], &families);
        recorded.clone().commit(dir.path()).unwrap();
        let loaded = StoreIdentity::load(dir.path()).unwrap();
        assert_eq!(loaded.tied_dims, recorded.tied_dims);
        assert_eq!(loaded.num_metrics, 2);
        assert_eq!(loaded.families, families);
        assert_eq!(loaded.layout(dir.path().into()).unwrap(), layout);
    }

    #[test]
    fn missing_identity_is_a_clear_error() {
        let dir = TempDir::new().unwrap();
        let err = StoreIdentity::load(dir.path()).unwrap_err();
        assert!(err.to_string().contains("store_identity.json"), "{err}");
    }

    fn identity(dir: &Path) -> StoreIdentity {
        let layout = EnnLayout::new(dir, false).unwrap();
        StoreIdentity::of(&layout, (1, 1), &[], &[Likelihood::Gaussian])
    }

    #[test]
    fn a_finished_store_or_a_foreign_one_is_rejected() {
        let dir = TempDir::new().unwrap();
        claim_store_dir(dir.path()).unwrap();
        identity(dir.path()).commit(dir.path()).unwrap();
        let err = claim_store_dir(dir.path()).unwrap_err();
        assert!(err.to_string().contains(".open"), "{err}");
        assert!(work_file(dir.path(), STORE_IDENTITY_FILE).exists());
        std::fs::remove_file(work_file(dir.path(), STORE_IDENTITY_FILE)).unwrap();
        std::fs::write(work_file(dir.path(), STORE_METADATA_FILE), "{}").unwrap();
        let err = claim_store_dir(dir.path()).unwrap_err();
        assert!(err.to_string().contains(".open"), "{err}");
    }

    fn work_file(dir: &Path, name: &str) -> PathBuf {
        dir.join(name)
    }

    #[test]
    fn an_unfinished_store_cannot_be_opened_and_is_replaced_by_a_new_one() {
        let dir = TempDir::new().unwrap();
        identity(dir.path()).record(dir.path()).unwrap();
        std::fs::write(work_file(dir.path(), STORE_METADATA_FILE), "{}").unwrap();
        let err = StoreIdentity::load(dir.path()).unwrap_err();
        assert!(err.to_string().contains("never finished"), "{err}");
        assert!(!holds_committed_store(dir.path()).unwrap());
        claim_store_dir(dir.path()).unwrap();
        assert!(!work_file(dir.path(), STORE_IDENTITY_FILE).exists());
        assert!(!work_file(dir.path(), STORE_METADATA_FILE).exists());
    }

    #[test]
    fn identity_written_before_the_commit_flag_existed_counts_as_committed() {
        let dir = TempDir::new().unwrap();
        identity(dir.path()).record(dir.path()).unwrap();
        let path = work_file(dir.path(), STORE_IDENTITY_FILE);
        let text = std::fs::read_to_string(&path).unwrap();
        let older = text.replace(",\"committed\":false", "");
        assert_ne!(older, text);
        std::fs::write(&path, older).unwrap();
        assert!(holds_committed_store(dir.path()).unwrap());
    }

    #[test]
    fn identity_written_with_the_retired_store_field_still_loads() {
        let dir = TempDir::new().unwrap();
        identity(dir.path()).commit(dir.path()).unwrap();
        let path = work_file(dir.path(), STORE_IDENTITY_FILE);
        let text = std::fs::read_to_string(&path).unwrap();
        let older = text.replacen(",\"generation\":", ",\"store\":\"LNN\",\"generation\":", 1);
        assert_ne!(older, text);
        std::fs::write(&path, older).unwrap();
        assert_eq!(StoreIdentity::load(dir.path()).unwrap().num_dim, 1);
    }

    #[test]
    fn a_store_written_before_families_is_rejected_with_a_version_error() {
        let dir = TempDir::new().unwrap();
        let old = r#"{"num_dim":1,"num_metrics":1,"weighting":false,"tied_dims":[],"y_bounds":[[0.0,1.0]],"committed":true,"natural_y":true}"#;
        std::fs::write(work_file(dir.path(), STORE_IDENTITY_FILE), old).unwrap();
        let err = StoreIdentity::load(dir.path()).unwrap_err().to_string();
        assert!(err.contains("format version 0") && err.contains("version 2"), "{err}");
    }
}
