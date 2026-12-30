mod kernel;
mod panels;
mod scan;

#[cfg(test)]
mod tests;

use ndarray::{s, Array2, ArrayView2};

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::exact::own_row_position;
use crate::lsm::query::SearchWithYResult;
use crate::lsm::query_threads::{map_chunks, worthwhile_threads, ThreadLimit};
use crate::lsm::route::copy_query_row;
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
        (train_x, train_y): (&MmapColumnStore, &MmapColumnStore),
        queries: &ArrayView2<f64>,
        search_k: usize,
        exclude_nearest: bool,
        metric: &ScaledMetric,
    ) -> Result<SearchWithYResult, BpannError> {
        let (num_queries, num_rows) = (queries.nrows(), train_x.nrows);
        let wanted = search_k.min(num_rows);
        if wanted == 0 || num_queries == 0 {
            return Ok((Array2::zeros((num_queries, 0)), Array2::zeros((num_queries, 0)), None));
        }
        let k = (wanted + usize::from(exclude_nearest)).min(num_rows);
        let found = self.nearest(train_x, queries, k, metric)?;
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
        let (dist2s, indices) = crate::lsm::query::trim_trailing_invalid_neighbor_cols(dist2s, indices);
        let y = outputs_of(train_y, &indices)?;
        Ok((dist2s, indices, Some(y)))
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

fn outputs_of(train_y: &MmapColumnStore, indices: &Array2<i64>) -> Result<Array2<f64>, BpannError> {
    let mut y = Array2::zeros((indices.len(), train_y.ncols));
    for (mut dst, &row) in y.rows_mut().into_iter().zip(indices) {
        if row >= 0 {
            dst.assign(&ndarray::ArrayView1::from(train_y.mmap_row_slice(row as usize)?));
        }
    }
    Ok(y)
}
