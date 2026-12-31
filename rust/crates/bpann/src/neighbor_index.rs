use std::path::{Path, PathBuf};

use ndarray::ArrayView2;

use crate::diskann_graph::{DiskAnnIndex, DISKANN_INDEX_DIR};
use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::flat::FlatIndex;
use crate::hnsw::HnswIndex;
use crate::lsm::query::SearchWithYResult;
use crate::lsm::LsmKdIndex;
use crate::mmap_store::MmapColumnStore;

pub const INDEX_KIND_FILE: &str = "neighbor_index.json";

pub const DISKANN_NO_METRIC_LEARNING: &str = "backing_store='diskann' does not support metric learning (weighting=True / ENNMetricLearning.AUTO). DiskANN builds its search graph for one fixed distance, and every change of the learned metric would require rebuilding the whole graph on disk. Use backing_store='lsm' for metric learning, or set weighting=False.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiskIndex {
    #[default]
    Lsm,
    DiskAnn,
}

impl DiskIndex {
    pub fn parse(name: &str) -> Result<Self, BpannError> {
        match name {
            "lsm" => Ok(Self::Lsm),
            "diskann" => Ok(Self::DiskAnn),
            other => Err(BpannError::InvalidParameter(format!(
                "backing_store must be 'lsm', 'diskann', 'flat' or 'hnsw', got {other:?}"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Lsm => "lsm",
            Self::DiskAnn => "diskann",
        }
    }

    pub fn check_metric_learning(self) -> Result<(), BpannError> {
        match self {
            Self::Lsm => Ok(()),
            Self::DiskAnn => Err(BpannError::InvalidParameter(DISKANN_NO_METRIC_LEARNING.to_string())),
        }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryIndex {
    Flat,
    Hnsw,
}

impl MemoryIndex {
    pub fn parse(name: &str) -> Option<Self> {
        [Self::Flat, Self::Hnsw].into_iter().find(|index| index.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Hnsw => "hnsw",
        }
    }
}

pub(crate) enum NeighborIndex {
    Lsm(Box<LsmKdIndex>),
    DiskAnn(Box<DiskAnnIndex>),
    Flat(FlatIndex),
    Hnsw(Box<HnswIndex>),
}

impl NeighborIndex {
    pub(crate) fn lsm_index(lsm: LsmKdIndex) -> Self {
        Self::Lsm(Box::new(lsm))
    }

    pub(crate) fn in_memory(index: MemoryIndex, num_dim: usize) -> Self {
        match index {
            MemoryIndex::Flat => Self::Flat(FlatIndex::new(num_dim)),
            MemoryIndex::Hnsw => Self::Hnsw(Box::new(HnswIndex::new(num_dim))),
        }
    }

    pub(crate) fn expect_metric_changes(&mut self) {
        if let Self::Hnsw(hnsw) = self {
            hnsw.expect_metric_changes();
        }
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

    pub(crate) fn check_metric_learning(&self) -> Result<(), BpannError> {
        match self {
            Self::Lsm(_) => DiskIndex::Lsm.check_metric_learning(),
            Self::DiskAnn(_) => DiskIndex::DiskAnn.check_metric_learning(),
            Self::Flat(_) | Self::Hnsw(_) => Ok(()),
        }
    }

    pub(crate) fn follow_metric(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric) -> Result<(), BpannError> {
        match self {
            Self::Hnsw(hnsw) => hnsw.follow_metric(train_x, metric),
            Self::Lsm(_) | Self::DiskAnn(_) | Self::Flat(_) => self.rebuild_scan_copy(train_x, metric),
        }
    }

    pub(crate) fn rebuild_stale(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric) -> Result<(), BpannError> {
        match self {
            Self::Lsm(lsm) => lsm.rebuild_stale_runs(metric.inv_scale()),
            Self::Hnsw(hnsw) => hnsw.rebuild_stale(train_x, metric),
            Self::DiskAnn(_) | Self::Flat(_) => Ok(()),
        }
    }

    pub(crate) fn stale_rows(&self, metric: &ScaledMetric) -> usize {
        match self {
            Self::Lsm(lsm) => lsm.stale_rows(metric),
            Self::Hnsw(hnsw) => hnsw.stale_rows(metric),
            Self::DiskAnn(_) | Self::Flat(_) => 0,
        }
    }

    pub(crate) fn rebuild_scan_copy(
        &mut self,
        train_x: &MmapColumnStore,
        metric: &ScaledMetric,
    ) -> Result<(), BpannError> {
        match self {
            Self::Flat(flat) => flat.sync_from_stores(train_x, metric, train_x.nrows),
            Self::Lsm(_) | Self::DiskAnn(_) | Self::Hnsw(_) => Ok(()),
        }
    }

    pub(crate) fn free_scan_copy(&mut self) {
        match self {
            Self::Flat(flat) => flat.reset(),
            Self::Lsm(_) | Self::DiskAnn(_) | Self::Hnsw(_) => {}
        }
    }

    pub(crate) fn lsm_mut(&mut self) -> Option<&mut LsmKdIndex> {
        match self {
            Self::Lsm(lsm) => Some(lsm.as_mut()),
            Self::DiskAnn(_) | Self::Flat(_) | Self::Hnsw(_) => None,
        }
    }

    pub(crate) fn lsm(&self) -> Option<&LsmKdIndex> {
        match self {
            Self::Lsm(lsm) => Some(lsm.as_ref()),
            Self::DiskAnn(_) | Self::Flat(_) | Self::Hnsw(_) => None,
        }
    }

    pub(crate) fn indexed_rows(&self) -> usize {
        match self {
            Self::Lsm(lsm) => lsm.indexed_rows(),
            Self::DiskAnn(g) => g.indexed_rows(),
            Self::Flat(flat) => flat.indexed_rows(),
            Self::Hnsw(hnsw) => hnsw.indexed_rows(),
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
            Self::Hnsw(hnsw) => {
                hnsw.reset();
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
            Self::Hnsw(hnsw) => hnsw.sync_from_stores(train_x, metric, end),
        }
    }

    pub(crate) fn persist(&mut self) -> Result<(), BpannError> {
        match self {
            Self::Lsm(lsm) => lsm.persist(),
            Self::DiskAnn(g) => g.persist(),
            Self::Flat(_) | Self::Hnsw(_) => Ok(()),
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
            Self::Hnsw(hnsw) => hnsw.search_trimmed(stores, queries, search_k, exclude_nearest, metric),
        }
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        match self {
            Self::Lsm(lsm) => lsm.memory_bytes(),
            Self::DiskAnn(_) => 0,
            Self::Flat(flat) => flat.memory_bytes(),
            Self::Hnsw(hnsw) => hnsw.memory_bytes(),
        }
    }

    pub(crate) fn page_memory_bytes(&self) -> usize {
        self.lsm().map_or(0, LsmKdIndex::page_memory_bytes)
    }

    pub(crate) fn scan_copy_bytes(&self) -> usize {
        match self {
            Self::Flat(flat) => flat.memory_bytes(),
            Self::Lsm(_) | Self::DiskAnn(_) | Self::Hnsw(_) => 0,
        }
    }

    pub(crate) fn memory_bytes_for(&self, num_rows: usize) -> usize {
        match self {
            Self::Flat(flat) => flat.memory_bytes_for(num_rows),
            Self::Hnsw(hnsw) => hnsw.memory_bytes_for(num_rows),
            Self::Lsm(_) | Self::DiskAnn(_) => 0,
        }
    }
}
