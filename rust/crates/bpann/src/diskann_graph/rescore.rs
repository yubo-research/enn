use ndarray::{Array2, ArrayView2};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::query::SearchWithYResult;
use crate::mmap_store::MmapColumnStore;

const CANDIDATE_FACTOR: usize = 2;

pub fn exclude_and_take(
    scored: &mut Vec<(f64, usize)>,
    query: &[f64],
    exclude_nearest: bool,
    take: usize,
    same_point: impl Fn(usize) -> Result<bool, BpannError>,
) -> Result<(), BpannError> {
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    if exclude_nearest && !query.is_empty() {
        let mut own = None;
        for (pos, &(_, row)) in scored.iter().enumerate() {
            if same_point(row)? {
                own = Some(pos);
                break;
            }
        }
        if let Some(pos) = own {
            scored.remove(pos);
        }
    }
    scored.truncate(take);
    Ok(())
}

pub(super) fn search_rescored(
    (total, rerank_floor): (usize, usize),
    candidates: impl Fn(&[f64], usize) -> Result<Vec<usize>, BpannError>,
    (train_x, train_y): (&MmapColumnStore, &MmapColumnStore),
    queries: &ArrayView2<f64>,
    search_k: usize,
    exclude_nearest: bool,
    metric: &ScaledMetric,
) -> Result<SearchWithYResult, BpannError> {
    let n_query = queries.nrows();
    let total = total.min(train_x.nrows);
    let k_eff = search_k.min(total);
    let num_metrics = train_y.ncols;
    if k_eff == 0 || n_query == 0 {
        return Ok((
            Array2::zeros((n_query, 0)),
            Array2::zeros((n_query, 0)),
            None,
        ));
    }
    let pool_k = if exclude_nearest {
        (k_eff + 1).min(total)
    } else {
        k_eff
    };
    let mut dist2s = Array2::from_elem((n_query, k_eff), f64::INFINITY);
    let mut indices = Array2::from_elem((n_query, k_eff), -1i64);
    let mut y_out = Array2::zeros((n_query * k_eff, num_metrics));
    let mut row_buf = vec![0.0f64; train_x.ncols];
    for q in 0..n_query {
        let query: Vec<f64> = queries.row(q).to_vec();
        let rows = candidates(&query, (pool_k * CANDIDATE_FACTOR).max(rerank_floor))?;
        let mut scored = Vec::with_capacity(rows.len());
        for row in rows.into_iter().filter(|&r| r < total) {
            train_x.read_row_into(row, &mut row_buf)?;
            scored.push((metric.sq_dist(&query, &row_buf), row));
        }
        exclude_and_take(&mut scored, &query, exclude_nearest, k_eff, |row| {
            let x = train_x.mmap_row_slice(row)?;
            Ok(x == query.as_slice() || metric.is_same_point(&query, x))
        })?;
        for (j, &(d, row)) in scored.iter().enumerate() {
            dist2s[[q, j]] = d;
            indices[[q, j]] = row as i64;
            y_out
                .row_mut(q * k_eff + j)
                .assign(&ndarray::ArrayView1::from(train_y.mmap_row_slice(row)?));
        }
    }
    let (d, i) = crate::lsm::query::trim_trailing_invalid_neighbor_cols(dist2s, indices);
    let y = crate::lsm::query::trim_y_neighbors(y_out, n_query, k_eff, i.ncols());
    Ok((d, i, Some(y)))
}
