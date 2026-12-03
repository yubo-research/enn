use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicUsize;
use std::sync::Mutex;

use ndarray::{Array1, Array2};

use super::BpannBackend;
use crate::error::BpannError;
use crate::index::IncrementalIndex;
use crate::lsm::{LsmKdIndex, LsmProfile};
use crate::mmap_store::MmapColumnStore;
use crate::observation::{self as obs, INDEX_BACKEND};
use crate::tuning::{DEFAULT_PENDING_FLUSH_THRESHOLD, DEFAULT_PENDING_HARD_FLUSH_THRESHOLD};

impl BpannBackend {
    pub fn new(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        scale_x: bool,
        x_scale: Array1<f64>,
    ) -> Result<Self, BpannError> {
        Self::open_stores(
            work_dir,
            train_x,
            train_y,
            train_yvar,
            (scale_x, x_scale),
            None,
        )?
        .finish_open()
    }

    pub fn new_lsm(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        scale_x: bool,
        x_scale: Array1<f64>,
        profile: LsmProfile,
    ) -> Result<Self, BpannError> {
        Self::open_stores(
            work_dir,
            train_x,
            train_y,
            train_yvar,
            (scale_x, x_scale),
            Some(profile),
        )?
        .finish_open()
    }

    pub fn new_empty_lsm(
        work_dir: PathBuf,
        num_dim: usize,
        num_metrics: usize,
        profile: LsmProfile,
    ) -> Result<Self, BpannError> {
        Self::new_lsm(
            work_dir,
            Array2::zeros((0, num_dim)),
            Array2::zeros((0, num_metrics)),
            None,
            false,
            Array1::ones(num_dim),
            profile,
        )
    }

    pub fn reopen_lsm(work_dir: PathBuf, profile: LsmProfile) -> Result<Self, BpannError> {
        let (num_dim, num_metrics, scale_x) = read_reopen_metadata(&work_dir)?;
        let mut backend = Self::open_stores(
            work_dir,
            Array2::zeros((0, num_dim)),
            Array2::zeros((0, num_metrics)),
            None,
            (scale_x, Array1::ones(num_dim)),
            Some(profile),
        )?;
        backend.load_metric_marker()?;
        backend.finish_open()
    }

    fn open_stores(
        work_dir: PathBuf,
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        (scale_x, x_scale): (bool, Array1<f64>),
        lsm_profile: Option<LsmProfile>,
    ) -> Result<Self, BpannError> {
        obs::bpann_validate_dim_limits(train_x.ncols())?;
        fs::create_dir_all(&work_dir).map_err(|e| BpannError::InvalidParameter(e.to_string()))?;
        let store_lock = crate::store_file::bpann_lock_store(&work_dir)?;
        obs::bpann_validate_index_backend(&work_dir, INDEX_BACKEND)?;
        let num_obs_counter = obs::NumObsCounter::open(&work_dir)?;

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
        let index_dir = work_dir.join("index");
        let indexed_rows = obs::bpann_load_indexed_rows(&work_dir).unwrap_or(0).min(n);
        let mut index = IncrementalIndex::new(index_dir.clone());
        let header_path = index_dir.join("header.json");
        let is_legacy = header_path.exists()
            && !fs::read_to_string(&header_path)
                .unwrap_or_default()
                .contains("\"lsm\"");
        let lsm = match lsm_profile {
            Some(profile) => Some(open_lsm_index(index_dir, num_dim, num_metrics, profile, n)?),
            None => {
                if is_legacy && indexed_rows > 0 {
                    let adopted = index.adopt_persisted()?;
                    if !adopted || index.indexed_rows > indexed_rows {
                        index.reset();
                    }
                }
                None
            }
        };
        Ok(Self {
            work_dir,
            train_x: train_x_store,
            train_y: train_y_store,
            train_yvar: train_yvar_store,
            num_dim,
            num_metrics,
            scale_x,
            x_scale,
            index,
            lsm,
            pending_flush_threshold: DEFAULT_PENDING_FLUSH_THRESHOLD,
            pending_hard_flush_threshold: DEFAULT_PENDING_HARD_FLUSH_THRESHOLD,
            defer_append_indexing: true,
            pending_unindexed: AtomicUsize::new(n.saturating_sub(indexed_rows)),
            rows_since_release: 0,
            indexed_rows_written: indexed_rows,
            index_dirty: Mutex::new(indexed_rows < n),
            num_obs_counter,
            store_lock,
        })
    }

    fn finish_open(mut self) -> Result<Self, BpannError> {
        let n = self.train_x.nrows;
        self.insert_unindexed_rows()?;
        if self.lsm.is_some() {
            self.indexed_rows_written = self.indexed_rows();
        }
        obs::bpann_write_metadata(
            &self.work_dir,
            n,
            self.num_dim,
            self.num_metrics,
            self.scale_x,
            self.indexed_rows(),
        )?;
        self.num_obs_counter.set(n);
        Ok(self)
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
            false,
            Array1::ones(num_dim),
        )
    }

    pub fn reopen(work_dir: PathBuf) -> Result<Self, BpannError> {
        let (num_dim, num_metrics, scale_x) = read_reopen_metadata(&work_dir)?;
        Self::new(
            work_dir,
            Array2::zeros((0, num_dim)),
            Array2::zeros((0, num_metrics)),
            None,
            scale_x,
            Array1::ones(num_dim),
        )
    }
}

fn read_reopen_metadata(work_dir: &std::path::Path) -> Result<(usize, usize, bool), BpannError> {
    let text = fs::read_to_string(work_dir.join("metadata.json"))
        .map_err(|e| BpannError::InvalidParameter(e.to_string()))?;
    let num_dim = crate::observation::parse_json_usize_field(&text, "num_dim")
        .ok_or_else(|| BpannError::InvalidParameter("missing num_dim".to_string()))?;
    let num_metrics = crate::observation::parse_json_usize_field(&text, "num_metrics")
        .ok_or_else(|| BpannError::InvalidParameter("missing num_metrics".to_string()))?;
    Ok((num_dim, num_metrics, text.contains("\"scale_x\":true")))
}

fn open_lsm_index(
    index_dir: PathBuf,
    num_dim: usize,
    num_metrics: usize,
    profile: LsmProfile,
    stored_rows: usize,
) -> Result<LsmKdIndex, BpannError> {
    let mut lsm = LsmKdIndex::new_with_profile(index_dir, num_dim, num_metrics, profile);
    if !lsm.adopt_persisted()? || lsm.indexed_rows() > stored_rows {
        lsm.reset();
    }
    Ok(lsm)
}
