use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::exact::own_row_position;
use crate::lsm::query::{trim_trailing_invalid_neighbor_cols, SearchWithYResult};
use crate::lsm::route::copy_query_row;
use crate::lsm::topk::TopKItem;
use crate::mmap_store::MmapColumnStore;

pub(crate) fn answer(
    (train_x, train_y): (&MmapColumnStore, &MmapColumnStore),
    queries: &ArrayView2<f64>,
    search_k: usize,
    exclude_nearest: bool,
    metric: &ScaledMetric,
    nearest: impl FnOnce(usize) -> Result<Vec<Vec<TopKItem>>, BpannError>,
) -> Result<SearchWithYResult, BpannError> {
    let (num_queries, num_rows) = (queries.nrows(), train_x.nrows);
    let wanted = search_k.min(num_rows);
    if wanted == 0 || num_queries == 0 {
        return Ok((Array2::zeros((num_queries, 0)), Array2::zeros((num_queries, 0)), None));
    }
    let found = nearest((wanted + usize::from(exclude_nearest)).min(num_rows))?;
    let mut dist2s = Array2::from_elem((num_queries, wanted), f64::INFINITY);
    let mut indices = Array2::from_elem((num_queries, wanted), -1i64);
    let (mut query, mut row) = (vec![0.0; train_x.ncols], vec![0.0; train_x.ncols]);
    for (q, mut items) in found.into_iter().enumerate() {
        if exclude_nearest {
            let query = copy_query_row(queries.row(q), &mut query);
            if let Some(own) = own_row_position(train_x, &items, query, metric, &mut row)? {
                items.remove(own);
            }
        }
        for (j, item) in items.iter().take(wanted).enumerate() {
            dist2s[[q, j]] = item.dist;
            indices[[q, j]] = i64::from(item.row_id);
        }
    }
    let (dist2s, indices) = trim_trailing_invalid_neighbor_cols(dist2s, indices);
    let y = outputs_of(train_y, &indices)?;
    Ok((dist2s, indices, Some(y)))
}

fn outputs_of(train_y: &MmapColumnStore, indices: &Array2<i64>) -> Result<Array2<f64>, BpannError> {
    let mut y = Array2::zeros((indices.len(), train_y.ncols));
    for (mut dst, &row) in y.rows_mut().into_iter().zip(indices) {
        if row >= 0 {
            dst.assign(&ArrayView1::from(train_y.mmap_row_slice(row as usize)?));
        }
    }
    Ok(y)
}
