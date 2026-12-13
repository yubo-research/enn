mod flush_controller;

pub use crate::disk_bpann::enn_backend::TrainRowsAtResult;
pub use crate::disk_bpann::DiskBpannEnnBackend;
pub(crate) use flush_controller::DiskBackendHandle;
pub use ennbo_bpann::mmap_store::MmapColumnStore;

use ndarray::{Array1, Array2, ArrayView2};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use crate::error::ENNError;

pub struct EnnBackend {
    handle: DiskBackendHandle,
}

fn disk_read<'a>(
    b: &'a Arc<RwLock<DiskBpannEnnBackend>>,
) -> Result<std::sync::RwLockReadGuard<'a, DiskBpannEnnBackend>, ENNError> {
    b.read()
        .map_err(|_| ENNError::InvalidParameter("disk backend lock poisoned".to_string()))
}

fn disk_write<'a>(
    b: &'a Arc<RwLock<DiskBpannEnnBackend>>,
) -> Result<std::sync::RwLockWriteGuard<'a, DiskBpannEnnBackend>, ENNError> {
    b.write()
        .map_err(|_| ENNError::InvalidParameter("disk backend lock poisoned".to_string()))
}

impl EnnBackend {
    pub fn new_disk(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
    ) -> Result<Self, ENNError> {
        let inner = DiskBpannEnnBackend::new(work_dir, train_x, train_y, train_yvar)?;
        Ok(Self {
            handle: DiskBackendHandle::new(inner),
        })
    }

    pub fn new_empty_disk(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
        pending_flush_threshold: Option<usize>,
    ) -> Result<Self, ENNError> {
        let inner = DiskBpannEnnBackend::new_empty_with_threshold(
            work_dir,
            num_dim,
            num_metrics,
            pending_flush_threshold,
        )?;
        Ok(Self {
            handle: DiskBackendHandle::new(inner),
        })
    }

    pub(crate) fn handle(&self) -> &DiskBackendHandle {
        &self.handle
    }

    fn read(&self) -> Result<std::sync::RwLockReadGuard<'_, DiskBpannEnnBackend>, ENNError> {
        disk_read(self.handle.data())
    }

    fn write(&self) -> Result<std::sync::RwLockWriteGuard<'_, DiskBpannEnnBackend>, ENNError> {
        disk_write(self.handle.data())
    }

    pub fn wait_for_flush(&self) -> Result<(), ENNError> {
        self.handle.wait_for_flush()
    }

    pub fn schedule_background_flush(&self) -> Result<(), ENNError> {
        self.handle.schedule_background_flush()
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

    pub fn mark_index_stale(&self) {
        if let Ok(mut g) = self.write() {
            g.mark_index_stale();
        }
    }

    pub fn append_rows(
        &mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        self.write()?.append_rows(x, y, yvar)
    }

    pub fn ensure_index_sync(&self) -> Result<(), ENNError> {
        self.handle.wait_for_flush()?;
        self.write()?.ensure_index_sync()
    }

    pub fn indexed_rows(&self) -> Result<usize, ENNError> {
        Ok(self.read()?.indexed_rows())
    }

    pub fn metric_scale(&self) -> Result<Option<Array1<f64>>, ENNError> {
        Ok(self.read()?.metric_scale())
    }

    pub fn set_metric_scale(&self, x_scale: &Array1<f64>) -> Result<(), ENNError> {
        self.handle.wait_for_flush()?;
        self.write()?.set_metric_scale(x_scale)
    }

    pub fn rebuild_stale_index(&self) -> Result<(), ENNError> {
        self.handle.wait_for_flush()?;
        self.write()?.rebuild_stale_index()
    }

    pub fn train_rows_at(&self, indices: &[usize]) -> Result<TrainRowsAtResult, ENNError> {
        self.read()?.train_rows_at(indices)
    }

    pub fn scattered_rows(
        &self,
        indices: &[usize],
    ) -> Result<(Array2<f64>, Array2<f64>), ENNError> {
        self.train_rows_at(indices).map(|(x, y, _)| (x, y))
    }

    pub fn y_rows(&self, start: usize, end: usize) -> Result<Array2<f64>, ENNError> {
        self.read()?.y_rows(start, end)
    }

    pub fn row_x(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        self.read()?.row_x(i)
    }

    pub fn row_y(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        self.read()?.row_y(i)
    }

    pub fn row_yvar(&self, i: usize) -> Result<Option<Array1<f64>>, ENNError> {
        self.read()?.row_yvar(i)
    }

    pub fn search(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), ENNError> {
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
        self.read()?.search(x, search_k, exclude_nearest)
    }

    pub fn index_memory_bytes(&self) -> Result<usize, ENNError> {
        self.read()?.index_memory_bytes()
    }

    pub fn index_len(&self) -> usize {
        self.len()
    }

    pub(crate) fn persist_index_to_disk(&self) -> Result<(), ENNError> {
        self.handle.persist_index_to_disk()
    }

    pub(crate) fn release_observation_pages(&self) -> Result<(), ENNError> {
        self.write()?.release_observation_pages()
    }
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
            array![[0.0, 0.0], [1.0, 0.0]],
            array![[0.0], [1.0]],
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
        assert!(backend.search(&array![[0.1, 0.2]].view(), 0, false).is_err());
        assert_eq!(backend.y_rows(0, 2).unwrap(), array![[0.0], [1.0]]);
        assert_eq!(backend.scattered_rows(&[1]).unwrap().1, array![[1.0]]);
        assert_eq!(backend.row_y(1).unwrap()[0], 1.0);
        assert!(backend.row_yvar(1).unwrap().is_none());
        assert!(backend.index_memory_bytes().is_ok());
        backend.mark_index_stale();
        backend.schedule_background_flush().unwrap();
        backend.wait_for_flush().unwrap();
        backend.release_observation_pages().unwrap();
    }

    #[test]
    fn empty_disk_backend_is_empty() {
        let dir = tempfile::TempDir::new().unwrap();
        let backend = EnnBackend::new_empty_disk(dir.path().to_path_buf(), 2, 1, None).unwrap();
        assert!(backend.is_empty());
        assert_eq!(disk_read(backend.handle().data()).unwrap().len(), 0);
    }
}
