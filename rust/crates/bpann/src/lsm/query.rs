use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use ndarray::{Array2, ArrayView2};

use crate::error::BpannError;
use crate::lsm::leaf::{score_leaf, LeafLayout, RowBatch};
use crate::lsm::topk::TopK;
use crate::lsm::node_ref::{size_ranks, NodeRef};
use crate::lsm::prefetch::{merge_adjacent, prefetch_coalesced};
use crate::lsm::run::LsmRun;
use crate::distance::{HeavyDims, ScaledMetric};
use crate::lsm::exact::{own_row_position, score_l0, score_rows};
use crate::mmap_store::MmapColumnStore;
use crate::ordered::OrderedFloat;

const PREFETCH_WINDOW: usize = 128;
const REFINE_LEAVES_PER_LN_N: f64 = 5.5;
const REFINE_MAX_BYTES: usize = 8 << 20;
const REFINE_CHUNK_QUERIES: usize = 256;

pub type SearchWithYResult = (Array2<f64>, Array2<i64>, Option<Array2<f64>>);

pub(crate) fn trim_trailing_invalid_neighbor_cols(
    dist2s: Array2<f64>,
    indices: Array2<i64>,
) -> (Array2<f64>, Array2<i64>) {
    let n_query = indices.nrows();
    let mut width = indices.ncols();
    while width > 0 && (0..n_query).all(|r| indices[[r, width - 1]] < 0) {
        width -= 1;
    }
    if width == indices.ncols() {
        (dist2s, indices)
    } else if width == 0 {
        (Array2::zeros((n_query, 0)), Array2::zeros((n_query, 0)))
    } else {
        (
            dist2s
                .slice_axis(ndarray::Axis(1), ndarray::Slice::from(..width))
                .to_owned(),
            indices
                .slice_axis(ndarray::Axis(1), ndarray::Slice::from(..width))
                .to_owned(),
        )
    }
}

pub fn trim_y_neighbors(y_arr: Array2<f64>, n_q: usize, orig_k: usize, new_k: usize) -> Array2<f64> {
    if new_k == orig_k {
        return y_arr;
    }
    let m = y_arr.ncols();
    let mut out = Array2::zeros((n_q * new_k, m));
    for q in 0..n_q {
        for j in 0..new_k {
            out.row_mut(q * new_k + j)
                .assign(&y_arr.row(q * orig_k + j));
        }
    }
    out
}

pub struct LsmSearchResult {
    pub dist2s: Array2<f64>,
    pub indices: Array2<i64>,
    pub y_neighbors: Option<Array2<f64>>,
}

type RouteEntry = Reverse<(OrderedFloat<f64>, u16, u16, NodeRef)>;
const _: () = assert!(std::mem::size_of::<RouteEntry>() == 24);


struct Route {
    q_idx: u32,
    heap: BinaryHeap<RouteEntry>,
    collected: usize,
    limit: usize,
    max_lb: f64,
    done: bool,
}

impl Route {
    fn new(
        runs: &[&LsmRun],
        ranks: &[u16],
        query: &[f64],
        inv_scale: &[f64],
        max_lb: f64,
        q_idx: u32,
        limit: usize,
    ) -> Self {
        let mut heap: BinaryHeap<RouteEntry> = BinaryHeap::with_capacity(runs.len() * 4);
        for (r_idx, run) in runs.iter().enumerate() {
            if run.num_rows > 0 {
                let run_lb = run.box_sq_dist(query, inv_scale);
                if run_lb <= max_lb {
                    heap.push(Reverse((
                        OrderedFloat(run_lb),
                        ranks[r_idx],
                        r_idx as u16,
                        NodeRef::id(run.root),
                    )));
                }
            }
        }
        Self {
            q_idx,
            heap,
            collected: 0,
            limit,
            max_lb,
            done: limit == 0,
        }
    }

    fn can_continue(&self) -> bool {
        self.heap.peek().is_some_and(|Reverse((lb, ..))| lb.0 <= self.max_lb)
    }

    fn next_node_page(&self) -> Option<(u16, usize)> {
        let Reverse((lb, _, r_idx, node)) = *self.heap.peek()?;
        if lb.0 > self.max_lb {
            return None;
        }
        node.page().map(|page| (r_idx, page))
    }

    fn step(&mut self, ctx: &RouteCtx<'_, '_, '_>, requests: &mut Vec<(u16, u32, u32)>) -> bool {
        if !self.can_continue() {
            return false;
        }
        let Some(Reverse((lb, rank, r_idx, node))) = self.heap.pop() else {
            return false;
        };
        let q_idx = self.q_idx;
        if let Some(leaf) = node.leaf() {
            requests.push((r_idx, leaf, q_idx));
            self.collected += 1;
            return self.collected < self.limit;
        }
        let split = node.split(ctx.runs[r_idx as usize]);
        let dim = split.dim;
        let [(near, _), (far, far_lb)] =
            split.children(ctx.queries[[q_idx as usize, dim]], ctx.inv_scale[dim], lb.0);
        self.heap.push(Reverse((lb, rank, r_idx, near)));
        if far_lb <= self.max_lb {
            self.heap.push(Reverse((OrderedFloat(far_lb), rank, r_idx, far)));
        }
        true
    }
}

struct RouteCtx<'a, 'r, 'v> {
    runs: &'a [&'r LsmRun],
    queries: &'a ArrayView2<'v, f64>,
    inv_scale: &'a [f64],
    heavy: &'a HeavyDims,
}

fn new_routes(ctx: &RouteCtx<'_, '_, '_>, max_lbs: &[f64], limit: usize) -> Vec<Route> {
    let mut q_row = vec![0.0f64; ctx.queries.ncols()];
    let ranks = size_ranks(ctx.runs);
    max_lbs
        .iter()
        .enumerate()
        .map(|(q, &max_lb)| {
            let q_slice = copy_query_row(ctx.queries.row(q), &mut q_row);
            Route::new(ctx.runs, &ranks, q_slice, ctx.inv_scale, max_lb, q as u32, limit)
        })
        .collect()
}

fn advance_routes(
    ctx: &RouteCtx<'_, '_, '_>,
    routes: &mut [Route],
    requests: &mut Vec<(u16, u32, u32)>,
) {
    let mut active: Vec<usize> = (0..routes.len()).filter(|&i| !routes[i].done).collect();
    let mut issued: HashSet<(u16, usize)> = HashSet::new();
    while !active.is_empty() {
        let mut fresh = Vec::new();
        for &i in &active {
            if let Some((r_idx, page)) = routes[i].next_node_page() {
                if issued.insert((r_idx, page)) {
                    fresh.push((r_idx, LsmRun::node_page_range(page)));
                }
            }
        }
        prefetch_coalesced(ctx.runs, fresh);
        active.retain(|&i| {
            let more = routes[i].step(ctx, requests);
            routes[i].done = !more;
            more
        });
    }
}

fn route_batch(
    ctx: &RouteCtx<'_, '_, '_>,
    max_lbs: &[f64],
    limit: usize,
    requests: &mut Vec<(u16, u32, u32)>,
) {
    let mut routes = new_routes(ctx, max_lbs, limit);
    advance_routes(ctx, &mut routes, requests);
}

fn route_until_full(
    ctx: &RouteCtx<'_, '_, '_>,
    budget: usize,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    let mut routes = new_routes(ctx, &vec![f64::INFINITY; tops.len()], budget);
    let mut requests: Vec<(u16, u32, u32)> = Vec::with_capacity(tops.len() * budget);
    loop {
        advance_routes(ctx, &mut routes, &mut requests);
        if requests.is_empty() {
            return Ok(());
        }
        execute_batched_reads(ctx.runs, &mut requests, ctx.queries, ctx.inv_scale, ctx.heavy, tops)?;
        requests.clear();
        for route in &mut routes {
            if !tops[route.q_idx as usize].is_full() && route.can_continue() {
                route.limit = route.collected + 1;
                route.done = false;
            }
        }
    }
}

fn refine_small_index(
    runs: &[&LsmRun],
    queries: &ArrayView2<f64>,
    inv_scale: &[f64],
    heavy: &HeavyDims,
    total_rows: usize,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    let leaves_bytes: usize = runs
        .iter()
        .map(|r| r.num_leaves * r.layout.page_bytes)
        .sum();
    if leaves_bytes > REFINE_MAX_BYTES {
        return Ok(());
    }
    let refine_budget = ((REFINE_LEAVES_PER_LN_N * (total_rows.max(2) as f64).ln()).ceil()
        as usize)
        .max(runs.len() + 2);
    let chunk = REFINE_CHUNK_QUERIES.min(queries.nrows());
    let mut reqs: Vec<(u16, u32, u32)> = Vec::with_capacity(chunk * refine_budget);
    for (c, tops_c) in tops.chunks_mut(REFINE_CHUNK_QUERIES).enumerate() {
        let start = c * REFINE_CHUNK_QUERIES;
        let q_c = queries.slice(ndarray::s![start..start + tops_c.len(), ..]);
        let max_lbs: Vec<f64> = tops_c.iter().map(|t| t.limit()).collect();
        let ctx = RouteCtx {
            runs,
            queries: &q_c,
            inv_scale,
            heavy,
        };
        reqs.clear();
        route_batch(&ctx, &max_lbs, refine_budget, &mut reqs);
        execute_batched_reads(runs, &mut reqs, &q_c, inv_scale, heavy, tops_c)?;
    }
    Ok(())
}

fn execute_batched_reads(
    runs: &[&LsmRun],
    requests: &mut [(u16, u32, u32)],
    queries: &ArrayView2<f64>,
    inv_scale: &[f64],
    heavy: &HeavyDims,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    if requests.is_empty() {
        return Ok(());
    }
    requests.sort_unstable_by_key(|&(r, l, _)| (Reverse(runs[r as usize].num_rows), r, l));
    let mut unique_pages: Vec<(u16, u32, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < requests.len() {
        let (r, l, _) = requests[i];
        let start = i;
        while i < requests.len() && requests[i].0 == r && requests[i].1 == l {
            i += 1;
        }
        unique_pages.push((r, l, start, i));
    }
    let max_page = runs.iter().map(|r| r.layout.page_bytes).max().unwrap_or(4096);
    let mut buf = vec![0u8; max_page];
    let mut q_row = vec![0.0f64; queries.ncols()];
    let groups = merge_adjacent(unique_pages.iter().map(|&(r, l, _, _)| (r, runs[r as usize].leaf_range(l))));
    let mut next_group = 0;
    for (p_idx, &(r_idx, leaf_id, start, end)) in unique_pages.iter().enumerate() {
        while let Some(&(first, r, range)) = groups.get(next_group) {
            if first >= p_idx + PREFETCH_WINDOW {
                break;
            }
            runs[r as usize].prefetch_range(range);
            next_group += 1;
        }
        let run = runs[r_idx as usize];
        run.read_leaf(leaf_id, &mut buf)?;
        for &(_, _, q_idx) in &requests[start..end] {
            let q_u = q_idx as usize;
            let row = queries.row(q_u);
            if let Some(s) = row.as_slice() {
                score_leaf(&run.layout, &buf, s, inv_scale, heavy, &mut tops[q_u]);
            } else {
                for (dst, &src) in q_row.iter_mut().zip(row.iter()) {
                    *dst = src;
                }
                score_leaf(&run.layout, &buf, &q_row, inv_scale, heavy, &mut tops[q_u]);
            }
        }
    }
    Ok(())
}

pub struct LsmSearchCtx<'a> {
    pub l0: &'a RowBatch,
    pub runs: &'a [&'a LsmRun],
    pub layout: &'a LeafLayout,
    pub train_x: &'a MmapColumnStore,
    pub train_y: &'a MmapColumnStore,
    pub indexed_rows: usize,
    pub metric: &'a ScaledMetric,
    pub leaf_budget: usize,
}

fn copy_query_row<'a>(row: ndarray::ArrayView1<'_, f64>, scratch: &'a mut [f64]) -> &'a [f64] {
    for (dst, &src) in scratch.iter_mut().zip(row.iter()) {
        *dst = src;
    }
    scratch
}

fn finalize_results(
    ctx: &LsmSearchCtx<'_>,
    queries: &ArrayView2<f64>,
    tops: Vec<TopK>,
    k_eff: usize,
    exclude_nearest: bool,
) -> Result<LsmSearchResult, BpannError> {
    let n_query = queries.nrows();
    let mut dist2s = Array2::from_elem((n_query, k_eff), f64::INFINITY);
    let mut indices = Array2::from_elem((n_query, k_eff), -1i64);
    let mut y_out = ctx
        .layout
        .inline_y
        .then(|| Array2::zeros((n_query * k_eff, ctx.layout.num_metrics)));
    let mut q_row = vec![0.0f64; ctx.layout.num_dim];
    for (q, top) in tops.into_iter().enumerate() {
        let q_slice = copy_query_row(queries.row(q), &mut q_row);
        let mut sorted = top.resolve(|row| {
            ctx.train_x
                .mmap_row_slice(row as usize)
                .map(|rx| ctx.metric.sq_dist(q_slice, rx))
        })?;
        if exclude_nearest {
            if let Some(pos) = own_row_position(ctx.train_x, &sorted, q_slice, ctx.metric)? {
                sorted.remove(pos);
            }
        }
        for (j, (id, d2, y)) in sorted.into_iter().take(k_eff).enumerate() {
            dist2s[[q, j]] = d2;
            indices[[q, j]] = id as i64;
            if let Some(ref mut y_arr) = y_out {
                for (m, &yv) in y.iter().enumerate() {
                    y_arr[[q * k_eff + j, m]] = yv;
                }
            }
        }
    }
    Ok(LsmSearchResult {
        dist2s,
        indices,
        y_neighbors: y_out,
    })
}

pub fn search_batch(
    ctx: &LsmSearchCtx<'_>,
    queries: &ArrayView2<f64>,
    search_k: usize,
    exclude_nearest: bool,
) -> Result<LsmSearchResult, BpannError> {
    let n_query = queries.nrows();
    let total_rows = ctx.train_x.nrows;
    let k_eff = search_k.min(total_rows);
    if k_eff == 0 || n_query == 0 {
        return Ok(LsmSearchResult {
            dist2s: Array2::zeros((n_query, 0)),
            indices: Array2::zeros((n_query, 0)),
            y_neighbors: None,
        });
    }
    let pool_k = if exclude_nearest {
        (k_eff + 1).min(total_rows)
    } else {
        k_eff
    };
    let inv_scale = ctx.metric.inv_scale();
    let mut tops: Vec<TopK> = (0..n_query).map(|_| TopK::new(pool_k)).collect();
    let mut q_row = vec![0.0f64; ctx.layout.num_dim];
    let exact = total_rows <= crate::lsm::profile::EXACT_SCAN_ROWS;
    let stores = (ctx.train_x, ctx.train_y);
    let metric = ctx.metric;
    for (q, top) in tops.iter_mut().enumerate() {
        let q_slice = copy_query_row(queries.row(q), &mut q_row);
        if exact {
            score_rows(stores, 0..total_rows, q_slice, metric, top)?;
            continue;
        }
        if !ctx.l0.is_empty() {
            score_l0(ctx.l0, q_slice, metric, top);
        }
        if ctx.indexed_rows < total_rows {
            score_rows(stores, ctx.indexed_rows..total_rows, q_slice, metric, top)?;
        }
    }
    if !exact && !ctx.runs.is_empty() {
        let route_ctx = RouteCtx {
            runs: ctx.runs,
            queries,
            inv_scale,
            heavy: ctx.metric.heavy_dims(),
        };
        route_until_full(&route_ctx, ctx.leaf_budget, &mut tops)?;
        refine_small_index(ctx.runs, queries, inv_scale, ctx.metric.heavy_dims(), total_rows, &mut tops)?;
    }
    finalize_results(ctx, queries, tops, k_eff, exclude_nearest)
}
