use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use ndarray::{Array2, ArrayView2};

use crate::error::BpannError;
use crate::lsm::leaf::{score_leaf, LeafLayout, RowBatch, TopK};
use crate::lsm::node_ref::{size_ranks, NodeRef};
use crate::lsm::prefetch::{merge_adjacent, prefetch_coalesced};
use crate::lsm::run::LsmRun;
use crate::mmap_store::MmapColumnStore;
use crate::ordered::OrderedFloat;

const PREFETCH_WINDOW: usize = 128;
const REFINE_LEAVES_PER_LN_N: f64 = 5.5;
const REFINE_MAX_BYTES: usize = 8 << 20;
const REFINE_MAX_QUERIES: usize = 8;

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

#[inline]
fn exact_sq_l2(a: &[f64], b: &[f64], scale_x: bool, x_scale: &[f64]) -> f64 {
    let mut dist = 0.0f64;
    if scale_x {
        for ((&ai, &bi), &s) in a.iter().zip(b.iter()).zip(x_scale.iter()) {
            let delta = ai / s - bi / s;
            dist += delta * delta;
        }
    } else {
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            let delta = ai - bi;
            dist += delta * delta;
        }
    }
    dist.max(0.0)
}

fn score_l0(l0: &RowBatch, query: &[f64], scale_x: bool, x_scale: &[f64], top: &mut TopK) {
    for i in 0..l0.len() {
        let dist = exact_sq_l2(query, l0.x_row(i), scale_x, x_scale);
        if dist <= top.limit() {
            top.offer(l0.ids[i], dist, l0.y_row(i));
        }
    }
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
        execute_batched_reads(ctx.runs, &mut requests, ctx.queries, ctx.inv_scale, tops)?;
        requests.clear();
        for route in &mut routes {
            if !tops[route.q_idx as usize].is_full() && route.can_continue() {
                route.limit = route.collected + 1;
                route.done = false;
            }
        }
    }
}

fn refine_small_batch(
    runs: &[&LsmRun],
    queries: &ArrayView2<f64>,
    inv_scale: &[f64],
    total_rows: usize,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    if queries.nrows() > REFINE_MAX_QUERIES {
        return Ok(());
    }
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
    let mut reqs: Vec<(u16, u32, u32)> = Vec::with_capacity(queries.nrows() * refine_budget);
    let max_lbs: Vec<f64> = tops.iter().map(|t| t.limit()).collect();
    let ctx = RouteCtx {
        runs,
        queries,
        inv_scale,
    };
    route_batch(&ctx, &max_lbs, refine_budget, &mut reqs);
    execute_batched_reads(runs, &mut reqs, queries, inv_scale, tops)
}

fn execute_batched_reads(
    runs: &[&LsmRun],
    requests: &mut [(u16, u32, u32)],
    queries: &ArrayView2<f64>,
    inv_scale: &[f64],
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
                score_leaf(&run.layout, &buf, s, inv_scale, &mut tops[q_u]);
            } else {
                for (dst, &src) in q_row.iter_mut().zip(row.iter()) {
                    *dst = src;
                }
                score_leaf(&run.layout, &buf, &q_row, inv_scale, &mut tops[q_u]);
            }
        }
    }
    Ok(())
}

fn is_exact_self(
    train_x: &MmapColumnStore,
    row_id: u32,
    query: &[f64],
    scale_x: bool,
    x_scale: &[f64],
) -> Result<bool, BpannError> {
    let rx = train_x.mmap_row_slice(row_id as usize)?;
    let d2 = crate::distance::row_sq_l2(
        ndarray::ArrayView1::from(query),
        ndarray::ArrayView1::from(rx),
        scale_x,
        ndarray::ArrayView1::from(x_scale),
    );
    Ok(d2 <= 1e-15)
}

fn score_pending(
    ctx: &LsmSearchCtx<'_>,
    total_rows: usize,
    query: &[f64],
    top: &mut TopK,
) -> Result<(), BpannError> {
    for row in ctx.indexed_rows..total_rows {
        let x = ctx.train_x.mmap_row_slice(row)?;
        let dist = exact_sq_l2(query, x, ctx.scale_x, ctx.x_scale);
        if dist <= top.limit() {
            let y = ctx.train_y.mmap_row_slice(row)?;
            top.offer(row as u32, dist, y);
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
    pub scale_x: bool,
    pub x_scale: &'a [f64],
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
        let mut sorted = top.into_sorted();
        if exclude_nearest && !sorted.is_empty() {
            let q_slice = copy_query_row(queries.row(q), &mut q_row);
            if sorted[0].1 <= 1e-15
                || is_exact_self(ctx.train_x, sorted[0].0, q_slice, ctx.scale_x, ctx.x_scale)?
            {
                sorted.remove(0);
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
    let inv_scale: Vec<f64> = if ctx.scale_x {
        ctx.x_scale.iter().map(|&s| 1.0 / s).collect()
    } else {
        vec![1.0; ctx.layout.num_dim]
    };
    let mut tops: Vec<TopK> = (0..n_query).map(|_| TopK::new(pool_k)).collect();
    let mut q_row = vec![0.0f64; ctx.layout.num_dim];
    for (q, top) in tops.iter_mut().enumerate() {
        let q_slice = copy_query_row(queries.row(q), &mut q_row);
        if !ctx.l0.is_empty() {
            score_l0(ctx.l0, q_slice, ctx.scale_x, ctx.x_scale, top);
        }
        if ctx.indexed_rows < total_rows {
            score_pending(ctx, total_rows, q_slice, top)?;
        }
    }
    if !ctx.runs.is_empty() {
        let route_ctx = RouteCtx {
            runs: ctx.runs,
            queries,
            inv_scale: &inv_scale,
        };
        route_until_full(&route_ctx, ctx.leaf_budget, &mut tops)?;
        refine_small_batch(ctx.runs, queries, &inv_scale, total_rows, &mut tops)?;
    }
    finalize_results(ctx, queries, tops, k_eff, exclude_nearest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::LsmKdIndex;
    use ndarray::Array2;
    use tempfile::TempDir;

    #[test]
    fn disjoint_region_runs_route_by_bbox_and_survive_reopen() {
        let dir = TempDir::new().unwrap();
        let d = 2;
        let m = 1;
        let mut train_x =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
        let mut train_y =
            MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
        let mut idx = LsmKdIndex::new(dir.path().join("idx"), d, m);
        let scale = [1.0, 1.0];

        let mut x1 = Array2::zeros((1200, d));
        let mut y1 = Array2::zeros((1200, m));
        for i in 0..1200 {
            x1[[i, 0]] = (i as f64) * 1e-4;
            x1[[i, 1]] = 0.0;
            y1[[i, 0]] = 1.0;
        }
        train_x.mmap_append(&x1.view()).unwrap();
        train_y.mmap_append(&y1.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
            .unwrap();

        let mut x2 = Array2::zeros((600, d));
        let mut y2 = Array2::zeros((600, m));
        for i in 0..600 {
            x2[[i, 0]] = 100.0 + (i as f64) * 1e-4;
            x2[[i, 1]] = 0.0;
            y2[[i, 0]] = 2.0;
        }
        train_x.mmap_append(&x2.view()).unwrap();
        train_y.mmap_append(&y2.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
            .unwrap();

        let q = Array2::from_shape_vec((2, d), vec![0.05, 0.0, 100.03, 0.0]).unwrap();
        let res = idx
            .search(&train_x, &train_y, &q.view(), 3, false, false, &scale)
            .unwrap();
        assert!(res.indices[[0, 0]] < 1200);
        assert!(res.indices[[1, 0]] >= 1200);

        idx.persist(false, &scale).unwrap();
        let mut reopened = LsmKdIndex::new(dir.path().join("idx"), d, m);
        assert!(reopened.adopt_persisted().unwrap());
        let res2 = reopened
            .search(&train_x, &train_y, &q.view(), 3, false, false, &scale)
            .unwrap();
        assert!(res2.indices[[0, 0]] < 1200);
        assert!(res2.indices[[1, 0]] >= 1200);
    }

    #[test]
    fn lnn_memory_runs_survive_persist_and_reopen() {
        let dir = TempDir::new().unwrap();
        let (d, m) = (3, 1);
        let mut train_x =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
        let mut train_y =
            MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
        let mut idx =
            LsmKdIndex::new_with_profile(dir.path().join("idx"), d, m, crate::lsm::LsmProfile::Lnn);
        let scale = [1.0; 3];
        let mut state = 777u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..70 {
            let x = Array2::from_shape_fn((1000, d), |_| next());
            let y = Array2::from_shape_fn((1000, m), |_| next());
            train_x.mmap_append(&x.view()).unwrap();
            train_y.mmap_append(&y.view()).unwrap();
            idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
                .unwrap();
        }
        let runs = idx.all_runs();
        assert!(runs.iter().any(|r| r.is_in_memory()) && runs.iter().any(|r| !r.is_in_memory()));
        assert!(runs.iter().all(|r| r.is_in_memory() == (r.num_rows <= crate::lsm::profile::LNN_MEMORY_RUN_ROWS)));
        let q = Array2::from_shape_fn((40, d), |_| next());
        let before = idx
            .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
            .unwrap();
        idx.persist(false, &scale).unwrap();
        let mut reopened =
            LsmKdIndex::new_with_profile(dir.path().join("idx"), d, m, crate::lsm::LsmProfile::Lnn);
        assert!(reopened.adopt_persisted().unwrap());
        assert!(reopened.all_runs().iter().all(|r| !r.is_in_memory()));
        let after = reopened
            .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
            .unwrap();
        assert_eq!(before.indices, after.indices);
    }

    #[test]
    fn batched_routing_answers_each_query_as_a_smaller_batch_would() {
        let dir = TempDir::new().unwrap();
        let (d, m) = (3, 1);
        let mut train_x =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
        let mut train_y =
            MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
        let mut idx =
            LsmKdIndex::new_with_profile(dir.path().join("idx"), d, m, crate::lsm::LsmProfile::Lnn);
        let scale = [1.0; 3];
        let mut state = 12345u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..6 {
            let x = Array2::from_shape_fn((1500, d), |_| next());
            let y = Array2::from_shape_fn((1500, m), |_| next());
            train_x.mmap_append(&x.view()).unwrap();
            train_y.mmap_append(&y.view()).unwrap();
            idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
                .unwrap();
        }
        let q = Array2::from_shape_fn((64, d), |_| next());
        let all = idx
            .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
            .unwrap();
        for half in 0..2 {
            let part = q.slice(ndarray::s![half * 32..(half + 1) * 32, ..]).to_owned();
            let res = idx
                .search(&train_x, &train_y, &part.view(), 5, false, false, &scale)
                .unwrap();
            for r in 0..32 {
                assert_eq!(res.indices.row(r), all.indices.row(half * 32 + r));
            }
        }
        assert!(all.indices.iter().all(|&i| i >= 0));
    }

    #[test]
    fn query_landing_in_an_empty_leaf_still_gets_k_neighbours() {
        use crate::lsm::output::OutputWriter;
        use crate::lsm::run::KdNode;
        let dir = TempDir::new().unwrap();
        let (d, m) = (2, 1);
        let layout = LeafLayout::new(d, m);
        let mut train_x =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
        let mut train_y =
            MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
        let x = Array2::from_shape_fn((50, d), |(i, _)| 0.2 + 0.001 * i as f64);
        let y = Array2::from_shape_fn((50, m), |(i, _)| i as f64);
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        let mut batch = RowBatch::with_capacity(d, m, 50);
        for i in 0..50 {
            batch.push(i as u32, &[x[[i, 0]], x[[i, 1]]], &[y[[i, 0]]]);
        }
        let (pn, pl) = (dir.path().join("r.nodes"), dir.path().join("r.leaves"));
        let mut out = OutputWriter::new(&pn, &pl, layout).unwrap();
        let full = out.emit_leaf(&batch, &(0..50).collect::<Vec<_>>()).unwrap();
        let empty = out.emit_leaf(&RowBatch::with_capacity(d, m, 0), &[]).unwrap();
        let root = out
            .push_node(KdNode { split_val: 0.5, left: full, right: empty, dim: 0, _pad: 0 })
            .unwrap();
        let run = out.into_run(50, root).unwrap();
        let runs = [&run];
        let l0 = RowBatch::with_capacity(d, m, 0);
        let ctx = LsmSearchCtx {
            l0: &l0,
            runs: &runs,
            layout: &layout,
            train_x: &train_x,
            train_y: &train_y,
            indexed_rows: 50,
            scale_x: false,
            x_scale: &[1.0, 1.0],
            leaf_budget: 1,
        };
        let q = Array2::from_shape_vec((20, d), (0..40).map(|i| 0.6 + 0.01 * i as f64).collect())
            .unwrap();
        let res = search_batch(&ctx, &q.view(), 10, false).unwrap();
        assert!(res.indices.iter().all(|&i| (0..50).contains(&i)), "{:?}", res.indices);
    }

    #[test]
    fn lnn_profile_persists_and_compacts_with_lnn_fan_in() {
        let dir = TempDir::new().unwrap();
        let d = 3;
        let m = 1;
        let mut train_x =
            MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
        let mut train_y =
            MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), m, None).unwrap();
        let mut idx =
            LsmKdIndex::new_with_profile(dir.path().join("idx"), d, m, crate::lsm::LsmProfile::Lnn);
        let scale = [1.0, 1.0, 1.0];

        let x = Array2::from_shape_fn((640, d), |(i, j)| ((i * 7 + j * 13) % 100) as f64 / 100.0);
        let y = Array2::from_shape_fn((640, m), |(i, _)| (i as f64) * 0.01);
        train_x.mmap_append(&x.view()).unwrap();
        train_y.mmap_append(&y.view()).unwrap();
        idx.sync_from_stores(&train_x, &train_y, false, &scale, train_x.nrows)
            .unwrap();
        let fan_in = crate::lsm::LsmProfile::Lnn.fan_in();
        assert!(idx.levels.first().map_or(0, Vec::len) < fan_in);
        assert!(idx.levels.len() >= 2 || !idx.compactions.is_empty());
        idx.persist(false, &scale).unwrap();

        let mut reopened = LsmKdIndex::new(dir.path().join("idx"), d, m);
        assert!(reopened.adopt_persisted().unwrap());
        let q = Array2::from_shape_vec((1, d), vec![0.25, 0.25, 0.25]).unwrap();
        let res = reopened
            .search(&train_x, &train_y, &q.view(), 5, false, false, &scale)
            .unwrap();
        assert_eq!(res.indices.ncols(), 5);
        assert!(res.y_neighbors.is_some());
    }
}
