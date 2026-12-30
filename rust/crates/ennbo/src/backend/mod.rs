mod open;
mod scan_copy;
mod stored_outputs;

pub(crate) use scan_copy::ScanCopy;
pub(crate) use stored_outputs::StoredOutputs;

pub use ennbo_bpann::mmap_store::MmapColumnStore;

use ennbo_bpann::lsm::query::SearchWithYResult;
use ennbo_bpann::neighbor_index::IndexKind;
use ennbo_bpann::BpannBackend;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::error::ENNError;

pub type TrainRowsAtResult = (Array2<f64>, Array2<f64>, Option<Array2<f64>>);

pub struct EnnBackend {
    store: RwLock<BpannBackend>,
}

fn lock_poisoned() -> ENNError {
    ENNError::Internal("disk backend lock poisoned".to_string())
}

impl EnnBackend {
    fn read(&self) -> Result<RwLockReadGuard<'_, BpannBackend>, ENNError> {
        self.store.read().map_err(|_| lock_poisoned())
    }

    fn write(&self) -> Result<RwLockWriteGuard<'_, BpannBackend>, ENNError> {
        self.store.write().map_err(|_| lock_poisoned())
    }

    pub fn len(&self) -> usize {
        self.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn shape(&self) -> (usize, usize) {
        self.read()
            .map(|g| (g.num_dim(), g.num_metrics()))
            .unwrap_or((0, 0))
    }

    pub fn num_dim(&self) -> usize {
        self.shape().0
    }

    pub fn num_metrics(&self) -> usize {
        self.shape().1
    }

    pub fn mark_index_stale(&self) -> Result<(), ENNError> {
        Ok(self.write()?.mark_index_stale()?)
    }

    pub fn has_yvar(&self) -> bool {
        self.read().map(|g| g.has_yvar()).unwrap_or(false)
    }

    pub fn append_layout(&self) -> Result<ennbo_bpann::observation::AppendLayout, ENNError> {
        Ok(self.read()?.append_layout())
    }

    pub fn pending_rows(&self) -> Result<usize, ENNError> {
        Ok(self.read()?.pending_rows())
    }

    pub fn append_rows(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        Ok(self.write()?.append_rows(x, y, yvar)?)
    }

    pub fn ensure_index_sync(&self) -> Result<(), ENNError> {
        Ok(self.write()?.ensure_index_sync()?)
    }

    pub fn indexed_rows(&self) -> Result<usize, ENNError> {
        Ok(self.read()?.indexed_rows())
    }

    pub fn metric_scale(&self) -> Result<Option<Array1<f64>>, ENNError> {
        Ok(self
            .read()?
            .metric_scale()
            .map(|s| Array1::from(s.to_vec())))
    }

    pub fn set_metric_scale(&self, x_scale: &Array1<f64>) -> Result<(), ENNError> {
        Ok(self.write()?.rescale_metric(x_scale)?)
    }

    pub fn rebuild_stale_index(&self) -> Result<(), ENNError> {
        Ok(self.write()?.rebuild_stale_index()?)
    }

    pub fn train_rows_at(&self, indices: &[usize]) -> Result<TrainRowsAtResult, ENNError> {
        Ok(self.read()?.train_rows_at(indices)?)
    }

    pub fn scattered_rows(
        &self,
        indices: &[usize],
    ) -> Result<(Array2<f64>, Array2<f64>), ENNError> {
        self.train_rows_at(indices).map(|(x, y, _)| (x, y))
    }

    pub fn y_rows(&self, start: usize, end: usize) -> Result<Array2<f64>, ENNError> {
        let g = self.read()?;
        let mut out = Array2::zeros((end.saturating_sub(start), g.num_metrics()));
        for (r, i) in (start..end).enumerate() {
            out.row_mut(r)
                .assign(&ArrayView1::from(g.mmap_row_y_and_yvar(i)?.0));
        }
        Ok(out)
    }

    pub fn row_x(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        Ok(Array1::from(self.read()?.mmap_row_slice(i)?.to_vec()))
    }

    pub fn row_y(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        let g = self.read()?;
        let (y, _) = g.mmap_row_y_and_yvar(i)?;
        Ok(Array1::from(y.to_vec()))
    }

    pub fn row_yvar(&self, i: usize) -> Result<Option<Array1<f64>>, ENNError> {
        let g = self.read()?;
        let (_, yvar) = g.mmap_row_y_and_yvar(i)?;
        Ok(yvar.map(|row| Array1::from(row.to_vec())))
    }

    fn check_query(&self, x: &ArrayView2<f64>, search_k: i32) -> Result<(), ENNError> {
        if search_k <= 0 {
            return Err(ENNError::InvalidParameter(format!(
                "search_k must be > 0, got {search_k}"
            )));
        }
        let num_dim = self.num_dim();
        if x.ncols() != num_dim {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), num_dim],
                got: x.shape().to_vec(),
            });
        }
        Ok(())
    }

    pub fn search(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
        self.check_query(x, search_k)?;
        Ok(self.read()?.search(x, search_k as usize, exclude_nearest)?)
    }

    pub(crate) fn search_with_y(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<SearchWithYResult, ENNError> {
        Ok(self
            .read()?
            .search_with_y(x, search_k as usize, exclude_nearest)?)
    }

    pub fn index_memory_bytes(&self) -> Result<usize, ENNError> {
        Ok(self.read()?.index_memory_bytes())
    }

    pub fn index_len(&self) -> usize {
        self.len()
    }

    pub(crate) fn persist_index_to_disk(&self) -> Result<(), ENNError> {
        Ok(self.write()?.persist_index_to_disk()?)
    }

    pub(crate) fn release_observation_pages(&self) -> Result<(), ENNError> {
        Ok(self.write()?.release_observation_pages()?)
    }
}

pub fn backend_index_kind(
    backend: &EnnBackend,
) -> Result<IndexKind, ENNError> {
    Ok(backend.read()?.index_kind())
}

pub(crate) fn store_still_present(backend: &EnnBackend) -> bool {
    backend.read().is_ok_and(|g| g.store_still_present())
}

impl Drop for EnnBackend {
    fn drop(&mut self) {
        if let Err(e) = self.persist_index_to_disk() {
            eprintln!("ennbo: persist_index_to_disk on drop failed: {e}");
        }
    }
}

#[cfg(test)]
mod backend_tests {
    use super::*;
    use ndarray::array;

    fn two_row_backend(dir: &tempfile::TempDir) -> EnnBackend {
        EnnBackend::new_disk(
            dir.path().to_path_buf(),
            (array![[0.0, 0.0], [1.0, 0.0]], array![[0.0], [1.0]], None),
            None,
        )
        .unwrap()
    }

    #[test]
    fn disk_backend_reports_rows_and_searches() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = two_row_backend(&dir);
        backend.ensure_index_sync().unwrap();
        assert_eq!(backend.len(), 2);
        assert_eq!(backend.index_len(), backend.len());
        assert_eq!((backend.num_dim(), backend.num_metrics()), (2, 1));
        let (_, idx) = backend
            .search(&array![[0.1, 0.2]].view(), 1, false)
            .unwrap();
        assert_eq!(idx[[0, 0]], 0);
        assert!(backend.search(&array![[0.1]].view(), 1, false).is_err());
        assert!(backend
            .search(&array![[0.1, 0.2]].view(), 0, false)
            .is_err());
        let (_, near, _) = backend
            .search_with_y(&array![[0.9, 0.0]].view(), 1, false)
            .unwrap();
        assert_eq!(near[[0, 0]], 1);
        assert_eq!(backend.y_rows(0, 2).unwrap(), array![[0.0], [1.0]]);
        assert_eq!(backend.scattered_rows(&[1]).unwrap().1, array![[1.0]]);
        assert_eq!(backend.row_x(1).unwrap(), array![1.0, 0.0]);
        assert_eq!(backend.row_y(1).unwrap()[0], 1.0);
        assert!(backend.row_yvar(1).unwrap().is_none());
        assert!(backend.index_memory_bytes().is_ok());
        backend.release_observation_pages().unwrap();
    }

    #[test]
    fn appended_rows_are_indexed_at_once_until_marked_stale() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = EnnBackend::new_empty_disk(dir.path().to_path_buf(), 2, 1).unwrap();
        backend
            .append_rows(
                &array![[0.0, 0.0], [1.0, 1.0]].view(),
                &array![[1.0], [2.0]].view(),
                None,
            )
            .unwrap();
        assert_eq!(backend.pending_rows().unwrap(), 0);
        assert_eq!(backend.indexed_rows().unwrap(), 2);
        backend.mark_index_stale().unwrap();
        assert_eq!(backend.pending_rows().unwrap(), 2);
        backend.ensure_index_sync().unwrap();
        assert_eq!(backend.pending_rows().unwrap(), 0);
    }

    #[test]
    fn append_rows_shape_error_maps_invalid_shape() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = EnnBackend::new_empty_disk(dir.path().to_path_buf(), 2, 1).unwrap();
        let err = backend
            .append_rows(&array![[0.0, 0.0, 0.0]].view(), &array![[0.0]].view(), None)
            .unwrap_err();
        assert!(matches!(err, ENNError::InvalidShape { .. }));
    }

    #[test]
    fn empty_disk_backend_is_empty() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = EnnBackend::new_empty_disk(dir.path().to_path_buf(), 2, 1).unwrap();
        assert!(backend.is_empty());
        assert_eq!(backend.read().unwrap().len(), 0);
        assert!(backend.write().is_ok());
    }
}
