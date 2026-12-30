use std::fs;
use std::path::PathBuf;

use ndarray::Array2;

use super::files::StoreFiles;
use super::BpannBackend;
use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;
use crate::neighbor_index::{IndexKind, NeighborIndex, FLAT_HAS_NO_WORK_DIR};
use crate::row_outputs::{REPLACED_MARKER_FILE, TRIALS_FILE};
use crate::observation as obs;

impl BpannBackend {
    pub fn new(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
    ) -> Result<Self, BpannError> {
        Self::new_with_index(work_dir, train_x, train_y, train_yvar, None)
    }

    pub fn new_with_index(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        index: Option<IndexKind>,
    ) -> Result<Self, BpannError> {
        Self::open_stores(work_dir, (train_x, train_y, train_yvar), index)?.finish_open()
    }

    pub fn reopen(work_dir: PathBuf) -> Result<Self, BpannError> {
        let (num_dim, num_metrics) = read_reopen_metadata(&work_dir)?;
        let mut backend = Self::open_stores(
            work_dir,
            (
                Array2::zeros((0, num_dim)),
                Array2::zeros((0, num_metrics)),
                None,
            ),
            None,
        )?;
        backend.load_metric_marker()?;
        backend.finish_open()
    }

    fn open_stores(
        work_dir: PathBuf,
        (train_x, train_y, train_yvar): (Array2<f64>, Array2<f64>, Option<Array2<f64>>),
        requested: Option<IndexKind>,
    ) -> Result<Self, BpannError> {
        obs::bpann_validate_dim_limits(train_x.ncols())?;
        if requested == Some(IndexKind::Flat) {
            return Err(flat_on_disk());
        }
        crate::heap::bound_heap_retention();
        crate::fd_limit::raise_open_file_limit();
        let files = StoreFiles::open(work_dir.clone())?;

        let num_dim = train_x.ncols();
        let num_metrics = train_y.ncols();
        let known_nrows = obs::bpann_load_num_obs(&work_dir);
        let mut train_x_store = MmapColumnStore::mmap_open_or_create(
            work_dir.join("train_x.bin"),
            num_dim,
            known_nrows,
        )?;
        let mut train_y_store = MmapColumnStore::mmap_open_or_create(
            work_dir.join("train_y.bin"),
            num_metrics,
            known_nrows,
        )?;
        let kind = IndexKind::resolve(&work_dir, requested, train_x_store.nrows > 0)?;
        if kind != IndexKind::Lsm {
            kind.record(&work_dir)?;
        }
        if train_x_store.nrows > 0 && train_x.nrows() > 0 {
            return Err(BpannError::InvalidParameter(format!(
                "work_dir already has {} persisted rows; refusing to ignore nonempty train_x/train_y (nrows={}). Reopen with empty arrays to resume, or use a fresh work_dir",
                train_x_store.nrows,
                train_x.nrows()
            )));
        }
        if train_x_store.nrows == 0 && train_x.nrows() > 0 {
            train_x_store.mmap_append(&train_x.view())?;
            train_y_store.mmap_append(&train_y.view())?;
        }
        if train_x_store.nrows == 0 {
            train_x_store.ensure_capacity(crate::mmap_store::MMAP_GROW_ROWS)?;
            train_y_store.ensure_capacity(crate::mmap_store::MMAP_GROW_ROWS)?;
            train_x_store.pretouch();
            train_y_store.pretouch();
        }
        let train_yvar_store =
            obs::bpann_open_or_append_yvar(&work_dir, num_metrics, train_yvar.as_ref())?;

        let n = train_x_store.nrows;
        let trials_path = work_dir.join(TRIALS_FILE);
        let extra_trials = match trials_path.exists() {
            true => Some(MmapColumnStore::open_zero_filled(trials_path, 1, n)?),
            false => None,
        };
        let outputs_replaced = work_dir.join(REPLACED_MARKER_FILE).exists();
        let index_dir = work_dir.join("index");
        let index = match kind {
            IndexKind::Lsm => {
                NeighborIndex::lsm_index(open_lsm_index(index_dir, num_dim, num_metrics, n)?)
            }
            IndexKind::DiskAnn => NeighborIndex::open_diskann(&work_dir, num_dim, n)?,
            IndexKind::Flat => return Err(flat_on_disk()),
        };
        let indexed_rows = index.indexed_rows().min(n);
        Ok(Self {
            files: Some(files),
            train_x: train_x_store,
            train_y: train_y_store,
            train_yvar: train_yvar_store,
            extra_trials,
            outputs_replaced,
            num_dim,
            num_metrics,
            metric: ScaledMetric::unscaled(num_dim),
            index,
            rows_since_release: 0,
            unpersisted_changes: indexed_rows < n,
        })
    }

    fn finish_open(mut self) -> Result<Self, BpannError> {
        self.finish_interrupted_replacement()?;
        let n = self.train_x.nrows;
        self.insert_unindexed_rows()?;
        if let Some(files) = self.files.as_mut() {
            obs::bpann_write_metadata(&files.work_dir, n, self.num_dim, self.num_metrics)?;
            obs::remove_retired_index_count(&files.work_dir)?;
            files.count_rows(n);
        }
        Ok(self)
    }

    pub fn new_in_memory(
        train_x: &Array2<f64>,
        train_y: &Array2<f64>,
        train_yvar: Option<&Array2<f64>>,
    ) -> Result<Self, BpannError> {
        let (num_dim, num_metrics) = (train_x.ncols(), train_y.ncols());
        obs::bpann_validate_dim_limits(num_dim)?;
        crate::heap::bound_heap_retention();
        let mut backend = Self {
            files: None,
            train_x: MmapColumnStore::in_memory(num_dim)?,
            train_y: MmapColumnStore::in_memory(num_metrics)?,
            train_yvar: None,
            extra_trials: None,
            outputs_replaced: false,
            num_dim,
            num_metrics,
            metric: ScaledMetric::unscaled(num_dim),
            index: NeighborIndex::flat(num_dim),
            rows_since_release: 0,
            unpersisted_changes: false,
        };
        let yvar = train_yvar.map(|v| v.view());
        backend.append_rows(&train_x.view(), &train_y.view(), yvar.as_ref())?;
        Ok(backend)
    }

    pub fn new_empty(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
    ) -> Result<Self, BpannError> {
        Self::new(
            work_dir,
            Array2::zeros((0, num_dim)),
            Array2::zeros((0, num_metrics)),
            None,
        )
    }

}

fn flat_on_disk() -> BpannError {
    BpannError::InvalidParameter(FLAT_HAS_NO_WORK_DIR.to_string())
}

fn read_reopen_metadata(work_dir: &std::path::Path) -> Result<(usize, usize), BpannError> {
    let bad = |e: String| BpannError::InvalidParameter(format!("metadata.json: {e}"));
    let text = fs::read_to_string(work_dir.join("metadata.json")).map_err(|e| bad(e.to_string()))?;
    let meta: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
    let usize_field = |name: &str| {
        meta.get(name)
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| bad(format!("missing {name}")))
    };
    Ok((usize_field("num_dim")?, usize_field("num_metrics")?))
}

fn open_lsm_index(
    index_dir: PathBuf,
    num_dim: usize,
    num_metrics: usize,
    stored_rows: usize,
) -> Result<LsmKdIndex, BpannError> {
    let mut lsm = LsmKdIndex::new(index_dir, num_dim, num_metrics);
    if !lsm.adopt_persisted()? || lsm.indexed_rows() > stored_rows {
        lsm.reset();
    }
    lsm.remove_unreferenced_files();
    Ok(lsm)
}
