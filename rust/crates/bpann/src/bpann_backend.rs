use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ndarray::{Array1, Array2, ArrayView2};

use crate::error::BpannError;
use crate::index::tree::Tree;
use crate::index::IncrementalIndex;
use crate::large_n_search::{search_store_and_pending, SearchPendingArgs};
use crate::lsm::query::trim_trailing_invalid_neighbor_cols;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;
use crate::observation::{self as obs, TrainRowsAt, MAX_NUM_DIM, MAX_RECORD_STRIDE};

mod flush_thresholds;
mod open;

pub fn search_indexed_and_pending(
    backend: &BpannBackend,
    query_rows: &[Vec<f64>],
    dist2s: &mut Array2<f64>,
    indices: &mut Array2<i64>,
    args: SearchPendingArgs<'_>,
) -> Result<(), BpannError> {
    search_store_and_pending(&backend.index, &backend.train_x, query_rows, dist2s, indices, args)
}

pub const PAPER_TEX_PATH: &str = "papers/bpann_2511.15557v1.tex";

pub use crate::tuning::{DEFAULT_PENDING_FLUSH_THRESHOLD, DEFAULT_PENDING_HARD_FLUSH_THRESHOLD};

pub struct BpannBackend {
    pub(crate) work_dir: PathBuf,
    pub(crate) train_x: MmapColumnStore,
    train_y: MmapColumnStore,
    train_yvar: Option<MmapColumnStore>,
    pub(crate) num_dim: usize,
    num_metrics: usize,
    pub(crate) scale_x: bool,
    pub(crate) x_scale: Array1<f64>,
    pub(crate) index: IncrementalIndex,
    pub(crate) lsm: Option<LsmKdIndex>,
    pending_flush_threshold: usize,
    pending_hard_flush_threshold: usize,
    defer_append_indexing: bool,
    pending_unindexed: AtomicUsize,
    rows_since_release: usize,
    indexed_rows_written: usize,
    index_dirty: Mutex<bool>,
    num_obs_counter: obs::NumObsCounter,
    store_lock: fs::File,
}

impl BpannBackend {
    pub fn with_defer_append_indexing(mut self, defer: bool) -> Self {
        self.defer_append_indexing = defer;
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

    pub fn ensure_index_sync_with_scale(
        &mut self,
        scale_x: bool,
        x_scale: &Array1<f64>,
    ) -> Result<(), BpannError> {
        if self.scale_x != scale_x || self.x_scale != *x_scale {
            (self.scale_x, self.x_scale) = (scale_x, x_scale.to_owned());
            if self.lsm.is_none() {
                self.reset_index();
            }
        }
        self.ensure_index_sync()
    }

    pub fn is_lsm(&self) -> bool {
        self.lsm.is_some()
    }

    fn reset_index(&mut self) {
        if let Some(lsm) = self.lsm.as_mut() {
            lsm.reset();
        } else {
            self.index.reset();
        }
        self.pending_unindexed.store(self.len(), Ordering::Relaxed);
        *self.index_dirty.lock().expect("index_dirty") = true;
    }

    pub fn indexed_rows(&self) -> usize {
        match &self.lsm {
            Some(lsm) => lsm.indexed_rows(),
            None => self.index.indexed_rows,
        }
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
        self.insert_unindexed_rows()
    }

    fn insert_unindexed_rows(&mut self) -> Result<(), BpannError> {
        let end = self.len();
        let x_rows_inserted = end.saturating_sub(self.indexed_rows());
        if let Some(lsm) = self.lsm.as_mut() {
            lsm.sync_from_stores(
                &self.train_x,
                &self.train_y,
                self.scale_x,
                self.x_scale.as_slice().unwrap(),
                end,
            )?;
        } else {
            self.index.ensure_sync_for_backend(
                &self.train_x,
                self.num_dim,
                self.scale_x,
                self.x_scale.as_slice().unwrap(),
                end,
            )?;
        }
        self.pending_unindexed.store(0, Ordering::Relaxed);
        self.rows_since_release += x_rows_inserted;
        if self.rows_since_release >= self.pending_hard_flush_threshold {
            self.release_observation_pages()?;
        }
        Ok(())
    }

    pub fn ensure_index_sync(&mut self) -> Result<(), BpannError> {
        if self.indexed_rows() < self.len() {
            self.insert_unindexed_rows()?;
        }
        self.pending_unindexed.store(0, Ordering::Relaxed);
        let idx_rows = self.indexed_rows();
        if idx_rows.abs_diff(self.indexed_rows_written) >= self.pending_hard_flush_threshold {
            obs::write_indexed_rows(&self.work_dir, idx_rows)?;
            self.indexed_rows_written = idx_rows;
        }
        Ok(())
    }

    pub fn release_observation_pages(&mut self) -> Result<(), BpannError> {
        self.rows_since_release = 0;
        self.train_x.release_resident_pages()?;
        self.train_y.release_resident_pages()?;
        if let Some(store) = self.train_yvar.as_mut() {
            store.release_resident_pages()?;
        }
        Ok(())
    }

    pub fn persist_index_to_disk(&mut self) -> Result<(), BpannError> {
        if !crate::store_file::bpann_store_still_present(&self.work_dir, &self.store_lock) {
            return Ok(());
        }
        let index_dirty = *self.index_dirty.lock().expect("index_dirty");
        if self.lsm.is_some() {
            if !index_dirty && self.indexed_rows() == self.train_x.nrows {
                self.pending_unindexed.store(0, Ordering::Relaxed);
                return Ok(());
            }
            self.insert_unindexed_rows()?;
            if let Some(lsm) = self.lsm.as_mut() {
                lsm.persist(self.scale_x, self.x_scale.as_slice().unwrap())?;
            }
            obs::bpann_write_metadata(
                &self.work_dir,
                self.train_x.nrows,
                self.num_dim,
                self.num_metrics,
                self.scale_x,
                self.indexed_rows(),
            )?;
            self.indexed_rows_written = self.indexed_rows();
            self.pending_unindexed.store(0, Ordering::Relaxed);
            *self.index_dirty.lock().expect("index_dirty") = false;
            return Ok(());
        }
        if !self
            .index
            .needs_disk_rewrite(index_dirty, self.train_x.nrows)
        {
            self.pending_unindexed.store(0, Ordering::Relaxed);
            *self.index_dirty.lock().expect("index_dirty") = false;
            return Ok(());
        }
        self.index.persist_to_disk_for_backend(
            &self.train_x,
            self.num_dim,
            self.scale_x,
            self.x_scale.as_slice().unwrap(),
            &self.work_dir,
            self.num_metrics,
        )?;
        self.indexed_rows_written = self.index.indexed_rows;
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
        if let Some(lsm) = self.lsm.as_ref() {
            return lsm.search_trimmed(
                &self.train_x,
                &self.train_y,
                queries,
                search_k,
                exclude_nearest,
                self.scale_x,
                self.x_scale.as_slice().unwrap(),
            );
        }
        let (d, i) = self.search(queries, search_k, exclude_nearest)?;
        Ok((d, i, None))
    }

    pub fn search(
        &self,
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
    ) -> Result<(Array2<f64>, Array2<i64>), BpannError> {
        if self.lsm.is_some() {
            let (d, i, _) = self.search_with_y(queries, search_k, exclude_nearest)?;
            return Ok((d, i));
        }
        let total = self.len();
        let n_query = queries.nrows();
        if total == 0 {
            return Ok((Array2::zeros((n_query, 0)), Array2::zeros((n_query, 0))));
        }
        let k_req = search_k.min(total);

        let k_eff = k_req;
        let pool_k = if exclude_nearest {
            (k_eff + 1).min(total)
        } else {
            k_eff
        };
        if k_eff == 0 {
            return Ok((Array2::zeros((n_query, 0)), Array2::zeros((n_query, 0))));
        }

        let mut dist2s = Array2::from_elem((n_query, k_eff), f64::INFINITY);
        let mut indices = Array2::from_elem((n_query, k_eff), -1i64);
        let scale_x = self.scale_x;
        let x_scale_vec = self.x_scale.as_slice().unwrap().to_vec();
        let query_rows: Vec<Vec<f64>> = (0..n_query).map(|q| queries.row(q).to_vec()).collect();

        search_store_and_pending(
            &self.index,
            &self.train_x,
            &query_rows,
            &mut dist2s,
            &mut indices,
            SearchPendingArgs {
                total,
                k_eff,
                pool_k,
                exclude_nearest,
                scale_x,
                x_scale: &x_scale_vec,
                num_dim: self.num_dim,
            },
        )?;
        Ok(trim_trailing_invalid_neighbor_cols(dist2s, indices))
    }

    pub fn index_snapshot(&self) -> Option<&Tree> {
        self.index.tree.as_ref()
    }

    pub fn page_bytes(&self) -> Vec<u8> {
        self.index
            .tree
            .as_ref()
            .map(Tree::page_bytes)
            .unwrap_or_default()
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
        match &self.lsm {
            Some(lsm) => lsm.memory_bytes(),
            None => self.index.index_memory_bytes(),
        }
    }

}

pub fn soft_sync_build(backend: &BpannBackend) -> Result<Option<IncrementalIndex>, BpannError> {
    if backend.is_lsm() {
        return Ok(None);
    }
    let end = backend.len();
    if backend.index.indexed_rows >= end {
        return Ok(None);
    }
    let mut working = backend.index.clone();
    working.ensure_sync_for_backend(
        &backend.train_x,
        backend.num_dim,
        backend.scale_x,
        backend.x_scale.as_slice().unwrap(),
        end,
    )?;
    Ok(Some(working))
}

pub fn soft_sync_publish(backend: &mut BpannBackend, built: IncrementalIndex) {
    backend.index = built;
    backend.pending_unindexed.store(0, Ordering::Relaxed);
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
