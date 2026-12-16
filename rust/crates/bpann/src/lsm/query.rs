use std::cmp::Reverse;

use ndarray::{Array2, ArrayView2};

use crate::distance::{HeavyDims, ScaledMetric};
use crate::error::BpannError;
use crate::lsm::exact::{own_row_position, score_l0_batch, score_rows_batch};
use crate::lsm::leaf::{LeafLayout, RowBatch};
use crate::lsm::leaf_score::{score_decoded_leaf, LeafScratch};
use crate::lsm::prefetch::merge_adjacent;
use crate::lsm::profile;
use crate::lsm::route::{self, RouteCtx};
use crate::lsm::run::LsmRun;
use crate::lsm::topk::TopK;
use crate::mmap_store::MmapColumnStore;

const PREFETCH_WINDOW: usize = 64;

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

fn score_pending_l0(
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

pub(crate) fn leaf_budget(runs: &[&LsmRun], layout: &LeafLayout, leaves_per_query: usize) -> usize {
    let small = profile::memory_run_rows(layout.num_dim, layout.num_metrics);
    let small_leaves = runs
        .iter()
        .filter(|r| r.num_rows > 0 && r.num_rows <= small)
        .count()
        .saturating_mul(profile::SMALL_RUN_LEAF_BUDGET);
    small_leaves
        .saturating_mul(leaves_per_query)
        .saturating_add(large_leaf_budget(runs, small, leaves_per_query))
        .max(1)
}

pub(crate) fn large_leaf_budget(runs: &[&LsmRun], small_rows: usize, leaves_per_query: usize) -> usize {
    let large = runs.iter().filter(|r| r.num_rows > small_rows).count();
    if large == 0 {
        return 0;
    }
    large
        .saturating_add(profile::LARGE_RUN_EXTRA_LEAVES)
        .saturating_mul(leaves_per_query)
}

fn route_until_full(
    search_ctx: &LsmSearchCtx<'_>,
    ctx: &RouteCtx<'_, '_, '_>,
    leaves_per_query: usize,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    crate::lsm::index_cache::pin_for_batch(ctx.runs, tops.len());
    for run in ctx.runs {
        run.prefetch_index_for_batch(tops.len());
    }
    let order = crate::lsm::node_ref::size_order(ctx.runs);
    let budget = leaf_budget(ctx.runs, search_ctx.layout, leaves_per_query);
    let live_runs = ctx.runs.iter().filter(|r| r.num_rows > 0).count().max(1);
    let small_rows = profile::memory_run_rows(search_ctx.layout.num_dim, search_ctx.layout.num_metrics);
    let large_budget = large_leaf_budget(ctx.runs, small_rows, leaves_per_query);
    let mut routes = route::new_routes(ctx, &order, tops.len(), (budget, large_budget, small_rows));
    let mut requests: Vec<(u16, u32, u32)> =
        Vec::with_capacity(tops.len() * budget.min(live_runs));
    let mut q_row = vec![0.0f64; ctx.queries.ncols()];
    let mut pending_l0 = true;
    loop {
        route::advance_routes(ctx, &mut routes, tops, &mut requests);
        if requests.is_empty() {
            if pending_l0 {
                score_pending_l0(search_ctx, ctx.queries, tops)?;
            }
            return Ok(());
        }
        execute_batched_reads(
            search_ctx,
            ctx.runs,
            &mut requests,
            ctx.queries,
            ctx.inv_scale,
            ctx.heavy,
            tops,
            &mut pending_l0,
        )?;
        requests.clear();
        for route in &mut routes {
            let top = &tops[route.q_idx as usize];
            if !top.is_full() {
                route.load_remaining(ctx, &order, &mut q_row);
                route.grant_large_leaves(1);
                if route.can_continue() {
                    route.wave_cap = route.collected + 1;
                    route.limit = route.limit.max(route.wave_cap);
                    route.done = false;
                }
            } else if route.collected < route.limit && route.can_beat(top.limit()) {
                route.wave_cap = route.limit;
                route.done = false;
            }
        }
    }
}

type PageSpan = (u16, u32, usize, usize);

fn score_unique_page(
    run: &LsmRun,
    buf: &[u8],
    reqs: &[(u16, u32, u32)],
    ctx: (&ArrayView2<f64>, &[f64], &HeavyDims),
    tops: &mut [TopK],
    (q_row, scratch): (&mut [f64], &mut LeafScratch),
) {
    let (queries, inv_scale, heavy) = ctx;
    scratch.decode_header(&run.layout, buf, inv_scale);
    for &(_, _, q_idx) in reqs {
        let q_u = q_idx as usize;
        let q_slice = route::copy_query_row(queries.row(q_u), q_row);
        score_decoded_leaf(&run.layout, scratch, buf, q_slice, inv_scale, heavy, &mut tops[q_u]);
    }
}

fn split_unique_pages(
    runs: &[&LsmRun],
    requests: &mut [(u16, u32, u32)],
) -> (Vec<PageSpan>, Vec<PageSpan>) {
    requests.sort_unstable_by_key(|&(r, l, _)| {
        (runs[r as usize].is_in_memory(), Reverse(runs[r as usize].num_rows), r, l)
    });
    let mut disk_pages = Vec::new();
    let mut mem_pages = Vec::new();
    let mut i = 0;
    while i < requests.len() {
        let (r, l, _) = requests[i];
        let start = i;
        while i < requests.len() && requests[i].0 == r && requests[i].1 == l {
            i += 1;
        }
        if runs[r as usize].is_in_memory() {
            mem_pages.push((r, l, start, i));
        } else {
            disk_pages.push((r, l, start, i));
        }
    }
    (disk_pages, mem_pages)
}

#[allow(clippy::too_many_arguments)]
fn execute_batched_reads(
    search_ctx: &LsmSearchCtx<'_>,
    runs: &[&LsmRun],
    requests: &mut [(u16, u32, u32)],
    queries: &ArrayView2<f64>,
    inv_scale: &[f64],
    heavy: &HeavyDims,
    tops: &mut [TopK],
    pending_l0: &mut bool,
) -> Result<(), BpannError> {
    if requests.is_empty() {
        return Ok(());
    }
    let (disk_pages, mem_pages) = split_unique_pages(runs, requests);
    let max_page = runs.iter().map(|r| r.layout.page_bytes).max().unwrap_or(crate::page::FORMAT_PAGE_BYTES);
    let mut buf = vec![0u8; max_page];
    let mut q_row = vec![0.0f64; queries.ncols()];
    let mut scratch = LeafScratch::new(search_ctx.layout.num_dim, search_ctx.layout.num_metrics);
    let groups = merge_adjacent(disk_pages.iter().map(|&(r, l, _, _)| (r, runs[r as usize].leaf_range(l))));
    let mut next_group = 0;
    while let Some(&(first, r, range)) = groups.get(next_group) {
        if first >= PREFETCH_WINDOW {
            break;
        }
        runs[r as usize].prefetch_range(range);
        next_group += 1;
    }
    if *pending_l0 {
        *pending_l0 = false;
        score_pending_l0(search_ctx, queries, tops)?;
    }
    let qctx = (queries, inv_scale, heavy);
    for &(r_idx, leaf_id, start, end) in &mem_pages {
        let run = runs[r_idx as usize];
        let page = run.leaf_bytes(leaf_id, &mut buf)?;
        score_unique_page(run, page, &requests[start..end], qctx, tops, (&mut q_row, &mut scratch));
    }
    for (p_idx, &(r_idx, leaf_id, start, end)) in disk_pages.iter().enumerate() {
        while let Some(&(first, r, range)) = groups.get(next_group) {
            if first >= p_idx + PREFETCH_WINDOW {
                break;
            }
            runs[r as usize].prefetch_range(range);
            next_group += 1;
        }
        let run = runs[r_idx as usize];
        let page = run.leaf_bytes(leaf_id, &mut buf)?;
        score_unique_page(run, page, &requests[start..end], qctx, tops, (&mut q_row, &mut scratch));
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
    pub leaves_per_query: usize,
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
    let mut row_buf = vec![0.0f64; ctx.layout.num_dim];
    let mut rescored = Vec::new();
    for top in &tops {
        top.rescore_candidates(&mut rescored);
    }
    ctx.train_x.prefetch_rows(&mut rescored);
    for (q, top) in tops.into_iter().enumerate() {
        let q_slice = route::copy_query_row(queries.row(q), &mut q_row);
        let mut sorted = top.resolve_items(|row| {
            ctx.train_x
                .read_row_into(row as usize, &mut row_buf)
                .map(|()| ctx.metric.sq_dist(q_slice, &row_buf))
        })?;
        if exclude_nearest {
            if let Some(pos) =
                own_row_position(ctx.train_x, &sorted, q_slice, ctx.metric, &mut row_buf)?
            {
                sorted.remove(pos);
            }
        }
        for (j, item) in sorted.iter().take(k_eff).enumerate() {
            dist2s[[q, j]] = item.dist;
            indices[[q, j]] = item.row_id as i64;
            if let Some(ref mut y_arr) = y_out {
                for (m, &yv) in item.y_slice().iter().enumerate() {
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
    let exact = crate::lsm::profile::use_exact_scan(total_rows, ctx.layout.num_dim);
    let stores = (ctx.train_x, ctx.train_y);
    let metric = ctx.metric;
    if exact {
        score_rows_batch(stores, 0..total_rows, queries, metric, &mut tops)?;
    } else if !ctx.runs.is_empty() {
        let route_ctx = RouteCtx {
            runs: ctx.runs,
            queries,
            inv_scale,
            heavy: ctx.metric.heavy_dims(),
        };
        route_until_full(ctx, &route_ctx, ctx.leaves_per_query, &mut tops)?;
    } else {
        score_pending_l0(ctx, queries, &mut tops)?;
    }
    finalize_results(ctx, queries, tops, k_eff, exclude_nearest)
}
