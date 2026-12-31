mod kernel;
mod panels;
mod scan;

#[cfg(test)]
mod tests;

use ndarray::{s, ArrayView2};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::found_rows;
use crate::lsm::query::SearchWithYResult;
use crate::lsm::query_threads::{map_chunks, worthwhile_threads, ThreadLimit};
use crate::lsm::topk::{TopK, TopKItem};
use crate::mmap_store::MmapColumnStore;
use panels::Panels;

const COORDS_SCANNED_PER_NS: usize = 16;

pub(crate) struct FlatIndex {
    panels: Panels,
}

impl FlatIndex {
    pub(crate) fn new(num_dim: usize) -> Self {
        Self { panels: Panels::new(num_dim) }
    }

    pub(crate) fn indexed_rows(&self) -> usize {
        self.panels.num_rows()
    }

    pub(crate) fn reset(&mut self) {
        self.panels.clear();
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.panels.memory_bytes()
    }

    pub(crate) fn memory_bytes_for(&self, num_rows: usize) -> usize {
        self.panels.memory_bytes_for(num_rows)
    }

    pub(crate) fn sync_from_stores(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric, end: usize) -> Result<(), BpannError> {
        self.panels.sync(train_x, metric, end)
    }

    pub(crate) fn search_trimmed(
        &self,
        stores: (&MmapColumnStore, &MmapColumnStore),
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
        metric: &ScaledMetric,
    ) -> Result<SearchWithYResult, BpannError> {
        found_rows::answer(stores, queries, search_k, exclude_nearest, metric, |k| {
            self.nearest(stores.0, queries, k, metric)
        })
    }

    fn nearest(
        &self,
        train_x: &MmapColumnStore,
        queries: &ArrayView2<f64>,
        k: usize,
        metric: &ScaledMetric,
    ) -> Result<Vec<Vec<TopKItem>>, BpannError> {
        let mut tops: Vec<TopK> = (0..queries.nrows()).map(|_| TopK::new(k)).collect();
        let query_ns = train_x.nrows * train_x.ncols / COORDS_SCANNED_PER_NS;
        let threads = worthwhile_threads(tops.len(), query_ns, ThreadLimit::IdleCpus);
        map_chunks(&mut tops, threads, |first, tops| {
            let mine = queries.slice(s![first..first + tops.len(), ..]);
            scan::offer_nearest(&self.panels, train_x, &mine, metric, tops)
        })
        .into_iter()
        .collect::<Result<(), _>>()?;
        tops.into_iter().map(|top| top.resolve_items(|_| Ok(0.0))).collect()
    }
}
