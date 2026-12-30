use std::path::{Path, PathBuf};

use ndarray::ArrayView2;

use crate::diskann_graph::{DiskAnnIndex, DISKANN_INDEX_DIR};
use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::flat::FlatIndex;
use crate::lsm::query::SearchWithYResult;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;

pub const INDEX_KIND_FILE: &str = "neighbor_index.json";

pub const DISKANN_NO_METRIC_LEARNING: &str = "backing_store='diskann' does not support metric learning (weighting=True / ENNMetricLearning.AUTO). DiskANN builds its search graph for one fixed distance, and every change of the learned metric would require rebuilding the whole graph on disk. Use backing_store='lsm' for metric learning, or set weighting=False.";

pub const FLAT_HAS_NO_WORK_DIR: &str = "backing_store='flat' keeps everything in memory and saves nothing, so it takes no work_dir. Omit work_dir, or use backing_store='lsm' to keep the rows on disk.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IndexKind {
    #[default]
    Lsm,
    DiskAnn,
    Flat,
}

impl IndexKind {
    pub fn parse(name: &str) -> Result<Self, BpannError> {
        match name {
            "lsm" => Ok(Self::Lsm),
            "diskann" => Ok(Self::DiskAnn),
            "flat" => Ok(Self::Flat),
            other => Err(BpannError::InvalidParameter(format!(
                "backing_store must be 'lsm', 'diskann' or 'flat', got {other:?}"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Lsm => "lsm",
            Self::DiskAnn => "diskann",
            Self::Flat => "flat",
        }
    }

    pub fn is_on_disk(self) -> bool {
        self != Self::Flat
    }

    pub fn supports_metric_learning(self) -> bool {
        self != Self::DiskAnn
    }

    pub fn check_metric_learning(self, metric_learning: bool) -> Result<(), BpannError> {
        if metric_learning && !self.supports_metric_learning() {
            return Err(BpannError::InvalidParameter(
                DISKANN_NO_METRIC_LEARNING.to_string(),
            ));
        }
        Ok(())
    }

    pub fn load(work_dir: &Path) -> Result<Option<Self>, BpannError> {
        crate::store_file::bpann_read_json::<Self>(&work_dir.join(INDEX_KIND_FILE))
    }

    pub fn record(self, work_dir: &Path) -> Result<(), BpannError> {
        crate::store_file::bpann_write_json(&work_dir.join(INDEX_KIND_FILE), &self)
    }

    pub fn resolve(
        work_dir: &Path,
        requested: Option<Self>,
        has_rows: bool,
    ) -> Result<Self, BpannError> {
        let stored = Self::load(work_dir)?;
        let kind = match (stored, requested) {
            (Some(s), Some(r)) if s != r => {
                return Err(BpannError::InvalidParameter(format!(
                    "work_dir uses backing_store={:?}, cannot reopen it as {:?}",
                    s.name(),
                    r.name()
                )))
            }
            (Some(s), _) => s,
            (None, Some(r)) if has_rows && r != Self::Lsm => {
                return Err(BpannError::InvalidParameter(format!(
                    "work_dir already holds an lsm store, cannot reopen it as {:?}",
                    r.name()
                )))
            }
            (None, r) => r.unwrap_or_default(),
        };
        Ok(kind)
    }
}

pub(crate) enum NeighborIndex {
    Lsm(Box<LsmKdIndex>),
    DiskAnn(Box<DiskAnnIndex>),
    Flat(FlatIndex),
}

impl NeighborIndex {
    pub(crate) fn lsm_index(lsm: LsmKdIndex) -> Self {
        Self::Lsm(Box::new(lsm))
    }

    pub(crate) fn flat(num_dim: usize) -> Self {
        Self::Flat(FlatIndex::new(num_dim))
    }

    pub(crate) fn open_diskann(
        work_dir: &Path,
        num_dim: usize,
        stored_rows: usize,
    ) -> Result<Self, BpannError> {
        let dir: PathBuf = work_dir.join(DISKANN_INDEX_DIR);
        Ok(Self::DiskAnn(Box::new(DiskAnnIndex::open(
            dir,
            num_dim,
            stored_rows,
        )?)))
    }

    pub(crate) fn kind(&self) -> IndexKind {
        match self {
            Self::Lsm(_) => IndexKind::Lsm,
            Self::DiskAnn(_) => IndexKind::DiskAnn,
            Self::Flat(_) => IndexKind::Flat,
        }
    }

    pub(crate) fn lsm_mut(&mut self) -> Option<&mut LsmKdIndex> {
        match self {
            Self::Lsm(lsm) => Some(lsm.as_mut()),
            Self::DiskAnn(_) | Self::Flat(_) => None,
        }
    }

    pub(crate) fn lsm(&self) -> Option<&LsmKdIndex> {
        match self {
            Self::Lsm(lsm) => Some(lsm.as_ref()),
            Self::DiskAnn(_) | Self::Flat(_) => None,
        }
    }

    pub(crate) fn indexed_rows(&self) -> usize {
        match self {
            Self::Lsm(lsm) => lsm.indexed_rows(),
            Self::DiskAnn(g) => g.indexed_rows(),
            Self::Flat(flat) => flat.indexed_rows(),
        }
    }

    pub(crate) fn reset(&mut self) -> Result<(), BpannError> {
        match self {
            Self::Lsm(lsm) => {
                lsm.reset();
                Ok(())
            }
            Self::DiskAnn(g) => g.reset(),
            Self::Flat(flat) => {
                flat.reset();
                Ok(())
            }
        }
    }

    pub(crate) fn sync_from_stores(
        &mut self,
        (train_x, train_y): (&MmapColumnStore, &MmapColumnStore),
        metric: &ScaledMetric,
        end: usize,
    ) -> Result<(), BpannError> {
        match self {
            Self::Lsm(lsm) => lsm.sync_from_stores(train_x, train_y, metric, end),
            Self::DiskAnn(g) => g.sync_from_stores(train_x, end),
            Self::Flat(flat) => flat.sync_from_stores(train_x, metric, end),
        }
    }

    pub(crate) fn persist(&mut self) -> Result<(), BpannError> {
        match self {
            Self::Lsm(lsm) => lsm.persist(),
            Self::DiskAnn(g) => g.persist(),
            Self::Flat(_) => Ok(()),
        }
    }

    pub(crate) fn search_trimmed(
        &self,
        stores: (&MmapColumnStore, &MmapColumnStore),
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
        metric: &ScaledMetric,
    ) -> Result<SearchWithYResult, BpannError> {
        let (train_x, train_y) = stores;
        match self {
            Self::Lsm(lsm) => {
                lsm.search_trimmed(train_x, train_y, queries, search_k, exclude_nearest, metric)
            }
            Self::DiskAnn(g) => {
                g.search_trimmed(train_x, train_y, queries, search_k, exclude_nearest, metric)
            }
            Self::Flat(flat) => flat.search_trimmed(stores, queries, search_k, exclude_nearest, metric),
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Lsm(lsm) => lsm.memory_bytes(),
            Self::DiskAnn(_) => 0,
            Self::Flat(flat) => flat.memory_bytes(),
        }
    }
}
