use ndarray::ArrayView2;

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::exact::{score_l0_batch, score_rows_batch};
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::query_threads::ThreadLimit;
use crate::lsm::run::LsmRun;
use crate::lsm::topk::TopK;
use crate::mmap_store::MmapColumnStore;

pub struct LsmSearchCtx<'a> {
    pub l0: &'a RowBatch,
    pub runs: &'a [&'a LsmRun],
    pub layout: &'a LeafLayout,
    pub train_x: &'a MmapColumnStore,
    pub train_y: &'a MmapColumnStore,
    pub indexed_rows: usize,
    pub metric: &'a ScaledMetric,
    pub leaves_per_query: usize,
    pub(crate) threads: ThreadLimit,
}

pub(super) fn score_pending_l0(
    search_ctx: &LsmSearchCtx<'_>,
    queries: &ArrayView2<f64>,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    if !search_ctx.l0.is_empty() {
        score_l0_batch(search_ctx.l0, queries, search_ctx.metric, tops);
    }
    let total_rows = search_ctx.train_x.nrows;
    if search_ctx.indexed_rows < total_rows {
        let stores = (search_ctx.train_x, search_ctx.train_y);
        score_rows_batch(stores, search_ctx.indexed_rows..total_rows, queries, search_ctx.metric, tops)?;
    }
    Ok(())
}
