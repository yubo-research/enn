use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView2};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;
use crate::observation::{self as obs, TrainRowsAt, MAX_NUM_DIM, MAX_RECORD_STRIDE};
use crate::io_pacer::IoPacer;

mod flush_thresholds;
mod open;

pub const PAPER_TEX_PATH: &str = "papers/bpann_2511.15557v1.tex";

pub use crate::tuning::{DEFAULT_PENDING_FLUSH_THRESHOLD, DEFAULT_PENDING_HARD_FLUSH_THRESHOLD};

pub struct BpannBackend {
    pub(crate) work_dir: PathBuf,
    pub(crate) train_x: MmapColumnStore,
    train_y: MmapColumnStore,
    train_yvar: Option<MmapColumnStore>,
    pub(crate) num_dim: usize,
    num_metrics: usize,
    pub(crate) metric: ScaledMetric,
    pub(crate) lsm: LsmKdIndex,
    pending_flush_threshold: usize,
    pending_hard_flush_threshold: usize,
    defer_append_indexing: bool,
    pending_unindexed: AtomicUsize,
    rows_since_release: usize,
    index_dirty: Mutex<bool>,
    num_obs_counter: obs::NumObsCounter,
    store_lock: fs::File,
    io_pacer: Option<IoPacer>,
}

impl BpannBackend {
    pub fn with_defer_append_indexing(mut self, defer: bool) -> Self {
        self.defer_append_indexing = defer;
        self
    }

    pub fn with_search_scope(mut self, scope: crate::lsm::profile::SearchScope) -> Self {
        self.lsm.set_search_scope(scope);
        self
    }

    pub fn defer_append_indexing(&self) -> bool {
        self.defer_append_indexing
    }

    pub fn pending_rows(&self) -> usize {
        self.pending_unindexed.load(Ordering::Relaxed)
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.train_x.nrows
    }

    pub fn num_dim(&self) -> usize {
        self.num_dim
    }

    pub fn num_metrics(&self) -> usize {
        self.num_metrics
    }

    pub fn mark_index_stale(&mut self) {
        self.reset_index();
    }

    fn reset_index(&mut self) {
        self.lsm.reset();
        self.pending_unindexed.store(self.len(), Ordering::Relaxed);
        *self.index_dirty.lock().expect("index_dirty") = true;
    }

    pub fn indexed_rows(&self) -> usize {
        self.lsm.indexed_rows()
    }

    pub fn append_row(
        &mut self,
        x: &Array1<f64>,
        y: &Array1<f64>,
        yvar: Option<&Array1<f64>>,
    ) -> Result<(), BpannError> {
        let x2 = x.clone().insert_axis(ndarray::Axis(0));
        let y2 = y.clone().insert_axis(ndarray::Axis(0));
        let yv2 = yvar.map(|v| v.clone().insert_axis(ndarray::Axis(0)));
        self.append_rows(
            &x2.view(),
            &y2.view(),
            yv2.as_ref().map(|a| a.view()).as_ref(),
        )
    }

    pub fn append_rows(
        &mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), BpannError> {
        if x.nrows() == 0 {
            return Ok(());
        }
        if x.ncols() != self.num_dim || y.ncols() != self.num_metrics || x.nrows() != y.nrows() {
            return Err(BpannError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        obs::bpann_check_append_row_limit(self.len() + x.nrows())?;
        let window = self.io_pacer.as_ref().map(IoPacer::start);
        let mapped = x.nrows() * self.mapped_row_bytes();
        self.train_x.mmap_append(x)?;
        self.train_y.mmap_append(y)?;
        obs::bpann_append_yvar_on_add(
            &self.work_dir,
            self.num_metrics,
            &mut self.train_yvar,
            yvar,
        )?;
        *self.index_dirty.lock().expect("index_dirty") = true;
        self.num_obs_counter.set(self.len());
        let inserted = self.insert_unindexed_rows();
        if let (Some(pacer), Some(window)) = (self.io_pacer.as_ref(), window) {
            pacer.finish(window, mapped as u64);
        }
        inserted
    }

    fn mapped_row_bytes(&self) -> usize {
        let yvar = self.train_yvar.as_ref().map_or(0, |s| s.row_bytes());
        self.train_x.row_bytes() + self.train_y.row_bytes() + yvar
    }

    fn insert_unindexed_rows(&mut self) -> Result<(), BpannError> {
        const RELEASE_OBS_BYTES: usize = 4 << 20;
        let end = self.len();
        let x_rows_inserted = end.saturating_sub(self.indexed_rows());
        self.lsm.sync_from_stores(
            &self.train_x,
            &self.train_y,
            &self.metric,
            end,
        )?;
        self.pending_unindexed.store(0, Ordering::Relaxed);
        self.rows_since_release += x_rows_inserted;
        let byte_rows = (RELEASE_OBS_BYTES / self.mapped_row_bytes().max(1)).max(1);
        let release_rows = self.pending_hard_flush_threshold.min(byte_rows);
        if self.rows_since_release >= release_rows {
            self.release_observation_pages()?;
        }
        Ok(())
    }

    pub fn ensure_index_sync(&mut self) -> Result<(), BpannError> {
        if self.indexed_rows() < self.len() {
            let window = self.io_pacer.as_ref().map(IoPacer::start);
            self.insert_unindexed_rows()?;
            if let (Some(pacer), Some(window)) = (self.io_pacer.as_ref(), window) {
                pacer.finish(window, 0);
            }
        }
        if self.rows_since_release > 0 && self.train_x.bytes_for_rows(self.len()) > (8 << 20) {
            self.release_observation_pages()?;
        }
        self.pending_unindexed.store(0, Ordering::Relaxed);
        Ok(())
    }

    pub fn release_observation_pages(&mut self) -> Result<(), BpannError> {
        self.rows_since_release = 0;
        self.train_x.release_resident_pages()?;
        self.train_y.release_resident_pages()?;
        if let Some(store) = self.train_yvar.as_mut() {
            store.release_resident_pages()?;
        }
        crate::heap::release_free_heap();
        Ok(())
    }

    pub fn persist_index_to_disk(&mut self) -> Result<(), BpannError> {
        if !crate::store_file::bpann_store_still_present(&self.work_dir, &self.store_lock) {
            return Ok(());
        }
        let index_dirty = *self.index_dirty.lock().expect("index_dirty");
        if !index_dirty && self.indexed_rows() == self.train_x.nrows {
            self.pending_unindexed.store(0, Ordering::Relaxed);
            return Ok(());
        }
        self.insert_unindexed_rows()?;
        self.lsm
            .persist(&self.metric)?;
        obs::bpann_write_metadata(
            &self.work_dir,
            self.train_x.nrows,
            self.num_dim,
            self.num_metrics,
        )?;
        self.pending_unindexed.store(0, Ordering::Relaxed);
        *self.index_dirty.lock().expect("index_dirty") = false;
        Ok(())
    }

    pub fn train_rows_at(&self, indices: &[usize]) -> Result<TrainRowsAt, BpannError> {
        obs::bpann_train_rows_at(
            self.len(),
            &self.train_x,
            &self.train_y,
            self.train_yvar.as_ref(),
            indices,
        )
    }

    pub fn search_with_y(
        &self,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
    ) -> Result<crate::lsm::query::SearchWithYResult, BpannError> {
        self.lsm.search_trimmed(
            &self.train_x,
            &self.train_y,
            queries,
            search_k,
            exclude_nearest,
            &self.metric,
        )
    }

    pub fn search(
        &self,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), BpannError> {
        let (d, i, _) = self.search_with_y(queries, search_k, exclude_nearest)?;
        Ok((d, i))
    }

    pub fn mmap_row_slice(&self, i: usize) -> Result<&[f64], BpannError> {
        self.train_x.mmap_row_slice(i)
    }

    pub fn mmap_row_y_and_yvar(&self, i: usize) -> Result<(&[f64], Option<&[f64]>), BpannError> {
        let y = self.train_y.mmap_row_slice(i)?;
        let yvar = match self.train_yvar.as_ref() {
            None => None,
            Some(store) => Some(store.mmap_row_slice(i)?),
        };
        Ok((y, yvar))
    }

    pub fn index_memory_bytes(&self) -> usize {
        self.lsm.memory_bytes()
    }
}

pub fn open_rejects_num_dim(num_dim: usize) -> Result<(), BpannError> {
    obs::bpann_validate_dim_limits(num_dim)
}

pub fn open_rejects_record_stride(num_dim: usize) -> Result<(), BpannError> {
    let record_stride = num_dim * std::mem::size_of::<f64>();
    if record_stride > MAX_RECORD_STRIDE {
        return Err(BpannError::InvalidParameter(format!(
            "record_stride {record_stride} exceeds maximum {MAX_RECORD_STRIDE}"
        )));
    }
    if num_dim > MAX_NUM_DIM {
        return Err(BpannError::InvalidParameter(format!(
            "num_dim {num_dim} exceeds maximum {MAX_NUM_DIM}"
        )));
    }
    Ok(())
}
