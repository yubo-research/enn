mod graph;
mod lists;
mod visited;

#[cfg(test)]
mod tests;

use ndarray::{s, ArrayView2};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::found_rows;
use crate::lsm::query::SearchWithYResult;
use crate::lsm::query_threads::{map_chunks, worthwhile_threads, ThreadLimit};
use crate::lsm::route::copy_query_row;
use crate::lsm::topk::{TopK, TopKItem};
use crate::mmap_store::MmapColumnStore;
use graph::{Graph, GraphParams, Scratch, Space};

const PARAMS: GraphParams = GraphParams { links: 10, build_width: 30 };
const MIN_SEARCH_WIDTH: usize = 30;
const SEARCH_WIDTH_PER_NEIGHBOR: usize = 3;
const TOLERATED_LN_SCALE_CHANGE: f64 = 0.3;
const REBUILT_AT_ONCE_ROWS: usize = 1_000;
const MOVED_PER_ADDED_ROW: usize = 30;
const QUERY_NS: usize = 30_000;

pub(crate) struct HnswIndex {
    current: Built,
    next: Option<Built>,
    expects_metric_changes: bool,
    scratch: Scratch,
}

struct Built {
    graph: Graph,
    metric: ScaledMetric,
}

impl Built {
    fn serves(&self, metric: &ScaledMetric) -> bool {
        let pairs = self.metric.inv_scale().iter().zip(metric.inv_scale());
        pairs.into_iter().all(|(built, now)| (built / now).ln().abs() <= TOLERATED_LN_SCALE_CHANGE)
    }
}

impl HnswIndex {
    pub(crate) fn new(num_dim: usize) -> Self {
        let current = Built { graph: Graph::new(PARAMS), metric: ScaledMetric::unscaled(num_dim) };
        Self { current, next: None, expects_metric_changes: false, scratch: Scratch::new() }
    }

    pub(crate) fn expect_metric_changes(&mut self) {
        self.expects_metric_changes = true;
    }

    pub(crate) fn indexed_rows(&self) -> usize {
        self.current.graph.num_rows()
    }

    pub(crate) fn reset(&mut self) {
        self.current.graph = Graph::new(PARAMS);
        self.next = None;
    }

    pub(crate) fn memory_bytes(&self) -> usize {
        self.graphs().map(Graph::memory_bytes).sum()
    }

    pub(crate) fn memory_bytes_for(&self, num_rows: usize) -> usize {
        let graphs = 1 + usize::from(self.expects_metric_changes || self.next.is_some());
        self.current.graph.memory_bytes_for(num_rows).saturating_mul(graphs)
    }

    fn graphs(&self) -> impl Iterator<Item = &Graph> {
        [&self.current].into_iter().chain(&self.next).map(|built| &built.graph)
    }

    pub(crate) fn sync_from_stores(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric, end: usize) -> Result<(), BpannError> {
        if self.indexed_rows() == 0 {
            self.current.metric = metric.clone();
        }
        while self.indexed_rows() < end {
            self.current.graph.insert_next(Space { train_x, metric }, &mut self.scratch);
            self.advance(train_x, metric, 1 + MOVED_PER_ADDED_ROW);
        }
        Ok(())
    }

    fn advance(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric, num_rows: usize) {
        let Some(mut next) = self.next.take() else {
            return;
        };
        let all = self.indexed_rows();
        for _ in 0..num_rows.min(all - next.graph.num_rows()) {
            next.graph.insert_next(Space { train_x, metric }, &mut self.scratch);
        }
        match next.graph.num_rows() == all {
            true => self.current = next,
            false => self.next = Some(next),
        }
    }

    pub(crate) fn follow_metric(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric) -> Result<(), BpannError> {
        if self.current.serves(metric) {
            self.next = None;
        } else if self.next.as_ref().is_none_or(|next| !next.serves(metric)) {
            self.next = Some(Built { graph: Graph::new(PARAMS), metric: metric.clone() });
        }
        if self.indexed_rows() <= REBUILT_AT_ONCE_ROWS {
            self.advance(train_x, metric, REBUILT_AT_ONCE_ROWS);
        }
        Ok(())
    }

    pub(crate) fn rebuild_stale(&mut self, train_x: &MmapColumnStore, metric: &ScaledMetric) -> Result<(), BpannError> {
        self.follow_metric(train_x, metric)?;
        self.advance(train_x, metric, self.indexed_rows());
        Ok(())
    }

    pub(crate) fn stale_rows(&self, metric: &ScaledMetric) -> usize {
        match self.current.serves(metric) {
            true => 0,
            false => self.indexed_rows(),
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
        let space = Space { train_x: stores.0, metric };
        found_rows::answer(stores, queries, search_k, exclude_nearest, metric, |k| {
            self.nearest(space, queries, k)
        })
    }

    fn nearest(&self, space: Space, queries: &ArrayView2<f64>, k: usize) -> Result<Vec<Vec<TopKItem>>, BpannError> {
        let mut tops: Vec<TopK> = (0..queries.nrows()).map(|_| TopK::new(k)).collect();
        let threads = worthwhile_threads(tops.len(), QUERY_NS, ThreadLimit::IdleCpus);
        map_chunks(&mut tops, threads, |first, tops| {
            let mine = queries.slice(s![first..first + tops.len(), ..]);
            self.offer_nearest(space, &mine, tops)
        })
        .into_iter()
        .collect::<Result<(), _>>()?;
        tops.into_iter().map(|top| top.resolve_items(|_| Ok(0.0))).collect()
    }

    fn offer_nearest(&self, space: Space, queries: &ArrayView2<f64>, tops: &mut [TopK]) -> Result<(), BpannError> {
        let mut buffer = vec![0.0; queries.ncols()];
        let mut scratch = Scratch::new();
        for (query, top) in queries.rows().into_iter().zip(tops) {
            let query = copy_query_row(query, &mut buffer);
            self.offer_linked(space, query, &mut scratch, top);
            let unseen = if top.is_full() { self.indexed_rows() } else { 0 };
            offer_rows(space, query, unseen, top)?;
        }
        Ok(())
    }

    fn offer_linked(&self, space: Space, query: &[f64], scratch: &mut Scratch, top: &mut TopK) {
        let width = MIN_SEARCH_WIDTH.max(SEARCH_WIDTH_PER_NEIGHBOR * top.k);
        if width >= self.indexed_rows() {
            return;
        }
        for graph in self.graphs() {
            graph.search(space, query, width, scratch);
            for (dist, row) in scratch.found() {
                top.offer(row, dist, &[]);
                graph.copies(row).take(top.k).for_each(|copy| top.offer(copy, dist, &[]));
            }
        }
    }
}

fn offer_rows(space: Space, query: &[f64], first: usize, top: &mut TopK) -> Result<(), BpannError> {
    for row in first..space.train_x.nrows {
        if let Some(dist) = space.metric.sq_dist_within(query, space.train_x.mmap_row_slice(row)?, top.limit()) {
            top.offer(row as u32, dist, &[]);
        }
    }
    Ok(())
}
