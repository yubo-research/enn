use ndarray::{Array1, Array2, ArrayView2};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::io_pacer::IoPacer;
use crate::memory::Reservation;
use crate::mmap_store::MmapColumnStore;
use crate::neighbor_index::NeighborIndex;
use crate::placement::IN_MEMORY_CANNOT_BE_SAVED;
use crate::row_outputs::{NewRows, RowOutputs};
use files::StoreFiles;
use crate::observation::{self as obs, TrainRowsAt, MAX_NUM_DIM, MAX_RECORD_STRIDE};

pub(crate) mod files;
mod memory;
mod open;
mod outputs;

pub const PAPER_TEX_PATH: &str = "papers/bpann_2511.15557v1.tex";

pub const RELEASE_AFTER_APPENDED_BYTES: usize = 4 << 20;

pub const RELEASE_AFTER_APPENDED_ROWS: usize = 3000;

pub const RELEASE_ON_SYNC_MIN_STORE_BYTES: usize = 8 << 20;

pub struct BpannBackend {
    pub(crate) files: Option<StoreFiles>,
    pub(crate) train_x: MmapColumnStore,
    train_y: MmapColumnStore,
    train_yvar: Option<MmapColumnStore>,
    extra_trials: Option<MmapColumnStore>,
    outputs_replaced: bool,
    pub(crate) num_dim: usize,
    num_metrics: usize,
    pub(crate) metric: ScaledMetric,
    pub(crate) index: NeighborIndex,
    rows_since_release: usize,
    unpersisted_changes: bool,
    memory: Reservation,
}

impl BpannBackend {
    pub fn with_io_pace(mut self, bytes_per_s: u64) -> Self {
        if let Some(files) = self.files.as_mut() {
            files.io_pacer = IoPacer::open(bytes_per_s, &files.work_dir);
        }
        self
    }

    pub fn with_metric_learning(mut self) -> Self {
        self.index.expect_metric_changes();
        self
    }

    fn io_pacer(&self) -> Option<&IoPacer> {
        self.files.as_ref()?.io_pacer.as_ref()
    }

    pub fn with_search_scope(mut self, scope: crate::lsm::profile::SearchScope) -> Self {
        if let Some(lsm) = self.index.lsm_mut() {
            lsm.set_search_scope(scope);
        }
        self
    }

    pub fn pending_rows(&self) -> usize {
        self.len().saturating_sub(self.indexed_rows())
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

    pub fn has_yvar(&self) -> bool {
        self.train_yvar.is_some()
    }

    pub fn append_layout(&self) -> obs::AppendLayout {
        obs::AppendLayout {
            num_dim: self.num_dim,
            num_metrics: self.num_metrics,
            stored_rows: self.len(),
            has_yvar: self.has_yvar(),
        }
    }

    pub fn mark_index_stale(&mut self) -> Result<(), BpannError> {
        self.index.reset()?;
        self.unpersisted_changes = true;
        Ok(())
    }

    pub fn indexed_rows(&self) -> usize {
        self.index.indexed_rows()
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
        let outputs = RowOutputs { y: *y, yvar: yvar.copied(), num_trials: None };
        self.append_outputs(x, &outputs)
    }

    pub fn append_outputs(&mut self, x: &ArrayView2<f64>, outputs: &RowOutputs) -> Result<(), BpannError> {
        if x.nrows() == 0 {
            return Ok(());
        }
        let (y, yvar) = (&outputs.y, outputs.yvar.as_ref());
        obs::bpann_check_append(self.append_layout(), x, y, yvar)?;
        outputs.check_trials()?;
        obs::bpann_check_append_row_limit(self.len() + x.nrows())?;
        self.reserve_memory_for(NewRows::of(x.nrows(), outputs))?;
        let window = self.io_pacer().map(IoPacer::start);
        let mapped = x.nrows() * self.mapped_row_bytes();
        self.train_x.mmap_append(x)?;
        self.append_trials(outputs)?;
        self.train_y.mmap_append(y)?;
        self.append_yvar(yvar)?;
        self.unpersisted_changes = true;
        let num_rows = self.len();
        if let Some(files) = self.files.as_mut() {
            files.count_rows(num_rows);
        }
        let inserted = self.insert_unindexed_rows();
        if let (Some(pacer), Some(window)) = (self.io_pacer(), window) {
            pacer.finish(window, mapped as u64);
        }
        inserted
    }

    fn mapped_row_bytes(&self) -> usize {
        let yvar = self.train_yvar.as_ref().map_or(0, |s| s.row_bytes());
        self.train_x.row_bytes() + self.train_y.row_bytes() + yvar
    }

    pub(crate) fn insert_unindexed_rows(&mut self) -> Result<(), BpannError> {
        let end = self.len();
        let x_rows_inserted = end.saturating_sub(self.indexed_rows());
        self.index
            .sync_from_stores((&self.train_x, &self.train_y), &self.metric, end)?;
        self.rows_since_release += x_rows_inserted;
        let byte_rows = (RELEASE_AFTER_APPENDED_BYTES / self.mapped_row_bytes().max(1)).max(1);
        let release_rows = RELEASE_AFTER_APPENDED_ROWS.min(byte_rows);
        if self.rows_since_release >= release_rows {
            self.release_observation_pages()?;
        }
        self.record_memory();
        Ok(())
    }

    pub fn ensure_index_sync(&mut self) -> Result<(), BpannError> {
        if self.indexed_rows() < self.len() {
            let window = self.io_pacer().map(IoPacer::start);
            self.insert_unindexed_rows()?;
            if let (Some(pacer), Some(window)) = (self.io_pacer(), window) {
                pacer.finish(window, 0);
            }
        }
        if self.rows_since_release > 0
            && self.train_x.bytes_for_rows(self.len()) > RELEASE_ON_SYNC_MIN_STORE_BYTES
        {
            self.release_observation_pages()?;
        }
        Ok(())
    }

    pub fn release_observation_pages(&mut self) -> Result<(), BpannError> {
        self.rows_since_release = 0;
        if self.files.is_none() {
            return Ok(());
        }
        self.train_x.release_resident_pages()?;
        self.train_y.release_resident_pages()?;
        if let Some(store) = self.train_yvar.as_mut() {
            store.release_resident_pages()?;
        }
        if let Some(store) = self.extra_trials.as_mut() {
            store.release_resident_pages()?;
        }
        crate::heap::release_free_heap();
        Ok(())
    }

    pub fn saves_rows(&self) -> bool {
        self.files.is_some()
    }

    pub fn store_still_present(&self) -> bool {
        self.files.as_ref().is_some_and(StoreFiles::still_present)
    }

    pub fn persist_index_to_disk(&mut self) -> Result<(), BpannError> {
        let Some(files) = self.files.as_ref() else {
            return Err(BpannError::InvalidParameter(IN_MEMORY_CANNOT_BE_SAVED.to_string()));
        };
        if !files.still_present() {
            return Ok(());
        }
        let work_dir = files.work_dir.clone();
        if !self.unpersisted_changes && self.pending_rows() == 0 {
            return Ok(());
        }
        self.insert_unindexed_rows()?;
        self.index.persist()?;
        obs::bpann_write_metadata(
            &work_dir,
            self.train_x.nrows,
            self.num_dim,
            self.num_metrics,
        )?;
        self.unpersisted_changes = false;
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

    fn search_index(
        &self,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
    ) -> Result<crate::lsm::query::SearchWithYResult, BpannError> {
        self.index.search_trimmed(
            (&self.train_x, &self.train_y),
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
        let (d, i, _) = self.search_index(queries, search_k, exclude_nearest)?;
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
