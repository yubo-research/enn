use ndarray::{s, Array2, ArrayView2};

use crate::error::BpannError;
use crate::lsm::exact::{own_row_position, score_rows_batch, separate_scan_ns};
use crate::lsm::leaf::LeafLayout;
use crate::lsm::leaf_wave::execute_batched_reads;
use crate::lsm::profile;
use crate::lsm::query_threads::{map_chunks, worthwhile_threads};
use crate::lsm::route::{self, RouteCtx};
use crate::lsm::run::LsmRun;
use crate::lsm::search_ctx::score_pending_l0;
pub use crate::lsm::search_ctx::LsmSearchCtx;
use crate::lsm::topk::TopK;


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
        route::advance_routes(ctx, &mut routes, tops, &mut requests, search_ctx.threads);
        if requests.is_empty() {
            if pending_l0 {
                score_pending_l0(search_ctx, ctx.queries, tops)?;
            }
            return Ok(());
        }
        execute_batched_reads(
            search_ctx,
            ctx,
            &mut requests,
            tops,
            std::mem::take(&mut pending_l0),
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
        let threads = separate_scan_ns(total_rows, ctx.layout.num_dim)
            .map_or(1, |query_ns| worthwhile_threads(n_query, query_ns, ctx.threads));
        map_chunks(&mut tops, threads, |first, chunk| {
            let mine = queries.slice(s![first..first + chunk.len(), ..]);
            score_rows_batch(stores, 0..total_rows, &mine, metric, chunk)
        })
        .into_iter()
        .collect::<Result<(), _>>()?;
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
