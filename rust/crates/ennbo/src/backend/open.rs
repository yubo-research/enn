use std::path::PathBuf;
use std::sync::RwLock;

use ennbo_bpann::neighbor_index::IndexKind;
use ennbo_bpann::BpannBackend;
use ndarray::Array2;

use super::EnnBackend;
use crate::error::ENNError;
use crate::layout::EnnLayout;
use crate::file_config::install_bpann_tuning_from_config;

fn apply_config_tuning(inner: BpannBackend) -> BpannBackend {
    inner.with_io_pace(ennbo_bpann::current_tuning().io_pace_bytes_per_s)
}

impl EnnBackend {
    fn from_store(store: BpannBackend) -> Self {
        Self {
            store: RwLock::new(apply_config_tuning(store)),
        }
    }

    pub fn new_disk(
        work_dir: PathBuf,
        (train_x, train_y, train_yvar): (Array2<f64>, Array2<f64>, Option<Array2<f64>>),
        backing_store: Option<IndexKind>,
    ) -> Result<Self, ENNError> {
        install_bpann_tuning_from_config().map_err(ENNError::InvalidParameter)?;
        let reopen = train_x.nrows() == 0
            && train_y.nrows() == 0
            && work_dir.join("metadata.json").exists();
        let store = if reopen {
            BpannBackend::reopen(work_dir)?
        } else {
            BpannBackend::new_with_index(work_dir, train_x, train_y, train_yvar, backing_store)?
        };
        Ok(Self::from_store(store))
    }

    pub(crate) fn open(
        layout: &EnnLayout,
        rows: (Array2<f64>, Array2<f64>, Option<Array2<f64>>),
        reopen: bool,
    ) -> Result<Self, ENNError> {
        match layout.work_dir() {
            Some(work_dir) => {
                let store = (!reopen).then(|| layout.backing_store());
                Self::new_disk(work_dir.to_path_buf(), rows, store)
            }
            None => {
                install_bpann_tuning_from_config().map_err(ENNError::InvalidParameter)?;
                let store = BpannBackend::new_in_memory(&rows.0, &rows.1, rows.2.as_ref())?;
                Ok(Self::from_store(store))
            }
        }
    }

    pub fn new_empty_disk(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
    ) -> Result<Self, ENNError> {
        install_bpann_tuning_from_config().map_err(ENNError::InvalidParameter)?;
        Ok(Self::from_store(BpannBackend::new_empty(
            work_dir,
            num_dim,
            num_metrics,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use tempfile::TempDir;

    #[test]
    fn reopen_uses_persisted_shape_not_placeholder_train_y() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().to_path_buf();
        let fresh = EnnBackend::new_disk(
            path.clone(),
            (
                array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                array![[0.0, 1.0], [1.0, 2.0], [1.0, 3.0]],
                None,
            ),
            None,
        )
        .expect("fresh");
        drop(fresh);
        let reopened = EnnBackend::new_disk(
            path,
            (Array2::zeros((0, 2)), Array2::zeros((0, 1)), None),
            None,
        )
        .expect("reopen");
        assert_eq!((reopened.len(), reopened.num_metrics()), (3, 2));
    }

    #[test]
    fn config_tuning_is_applied_to_new_stores() {
        let dir = TempDir::new().expect("tempdir");
        let store = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).expect("store");
        assert_eq!(apply_config_tuning(store).num_dim(), 2);
    }
}
