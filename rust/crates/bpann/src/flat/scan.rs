use ndarray::ArrayView2;

use super::kernel::{has_fast_kernel, within, Tile, TileDists, LANES, TILE_QUERIES};
use super::panels::{Block, Panels};
use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::route::copy_query_row;
use crate::lsm::topk::TopK;
use crate::mmap_store::MmapColumnStore;

const FIRST_PANELS: usize = 16;
const COARSE_STEPS: [usize; 2] = [256, 16];
const MIN_COARSE_PANELS: usize = 8;
const UNIT: f64 = f32::EPSILON as f64;

struct Pass {
    every: usize,
    except_every: Option<usize>,
}

impl Pass {
    fn coarse_to_fine(num_panels: usize) -> Vec<Self> {
        let useful = |every: &usize| num_panels / every >= MIN_COARSE_PANELS;
        let steps = COARSE_STEPS.into_iter().filter(useful).chain([1]);
        let mut except_every = None;
        steps.map(|every| Self { every, except_every: except_every.replace(every) }).collect()
    }

    fn visits(&self, panel: usize) -> bool {
        panel.is_multiple_of(self.every) && !self.except_every.is_some_and(|e| panel.is_multiple_of(e))
    }

    fn panels_of(&self, block: &Block, visited: &mut Vec<usize>) {
        let before = block.first_row / LANES;
        visited.clear();
        visited.extend((0..block.num_panels()).filter(|p| self.visits(before + p)));
    }
}

#[derive(Clone, Copy)]
struct Rounding {
    shift: f64,
    growth: f64,
    floor: f64,
}

impl Rounding {
    fn new(num_dim: usize, query_norm: f64, max_row_norm: f64) -> Self {
        Self {
            shift: UNIT * (query_norm + max_row_norm),
            growth: 1.0 + UNIT * (num_dim + 4) as f64,
            floor: (num_dim + 1) as f64 * f64::from(f32::MIN_POSITIVE),
        }
    }

    fn upper(&self, exact: f64) -> f32 {
        let bound = (exact.sqrt() + self.shift).powi(2) * self.growth + self.floor;
        match bound.is_finite() {
            true => (bound as f32).next_up(),
            false => f32::INFINITY,
        }
    }

    fn exact_at_most(&self, single: f32) -> f64 {
        let bound = ((f64::from(single) * self.growth + self.floor).sqrt() + self.shift).powi(2) * self.growth;
        if bound.is_nan() { f64::INFINITY } else { bound }
    }
}

struct QueryBatch<'a> {
    exact: &'a ArrayView2<'a, f64>,
    projected: Vec<f32>,
    norms: Vec<f64>,
}

struct Scan<'a> {
    train_x: &'a MmapColumnStore,
    metric: &'a ScaledMetric,
    batch: QueryBatch<'a>,
    hits: Vec<Vec<(u32, f32)>>,
    query: Vec<f64>,
    singles: Vec<f32>,
    fast: bool,
}

pub(super) fn offer_nearest(
    panels: &Panels,
    train_x: &MmapColumnStore,
    queries: &ArrayView2<f64>,
    metric: &ScaledMetric,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    let d = queries.ncols();
    let mut batch = QueryBatch { exact: queries, projected: Vec::with_capacity(queries.len()), norms: Vec::new() };
    let mut query = vec![0.0; d];
    for q in queries.rows() {
        let norm = panels.project_query(copy_query_row(q, &mut query), &mut batch.projected);
        batch.norms.push(norm);
    }
    let mut scan = Scan {
        train_x,
        metric,
        batch,
        hits: vec![Vec::new(); TILE_QUERIES],
        query,
        singles: Vec::new(),
        fast: has_fast_kernel(),
    };
    scan.offer_unindexed(panels.num_rows(), tops)?;
    let (mut width, mut visited) = (FIRST_PANELS, Vec::new());
    for pass in Pass::coarse_to_fine(panels.num_rows().div_ceil(LANES)) {
        for block in panels.blocks().iter().rev() {
            pass.panels_of(block, &mut visited);
            let mut rest = &visited[..];
            while !rest.is_empty() {
                let (now, later) = rest.split_at(width.min(rest.len()));
                for (t, tops) in tops.chunks_mut(TILE_QUERIES).enumerate() {
                    scan.offer_panels(block, now, t * TILE_QUERIES, tops)?;
                }
                rest = later;
                width = width.saturating_mul(2);
            }
        }
    }
    Ok(())
}

impl Scan<'_> {
    fn offer_unindexed(&mut self, first: usize, tops: &mut [TopK]) -> Result<(), BpannError> {
        for (q, top) in tops.iter_mut().enumerate() {
            for row in first..self.train_x.nrows {
                self.offer(q, row, top)?;
            }
        }
        Ok(())
    }

    fn offer(&mut self, q: usize, row: usize, top: &mut TopK) -> Result<(), BpannError> {
        let query = copy_query_row(self.batch.exact.row(q), &mut self.query);
        if let Some(dist) = self.metric.sq_dist_within(query, self.train_x.mmap_row_slice(row)?, top.limit()) {
            top.offer_bounded_unique(row as u32, crate::lsm::topk::Bounds::exact(dist), &[]);
        }
        Ok(())
    }

    fn offer_panels(&mut self, block: &Block, panels: &[usize], q0: usize, tops: &mut [TopK]) -> Result<(), BpannError> {
        let (d, nq) = (self.train_x.ncols, tops.len());
        let rounding: [Rounding; TILE_QUERIES] =
            std::array::from_fn(|i| Rounding::new(d, self.batch.norms.get(q0 + i).copied().unwrap_or(0.0), block.max_norm));
        let mut limits = [f32::INFINITY; TILE_QUERIES];
        for (limit, (top, r)) in limits.iter_mut().zip(tops.iter().zip(&rounding)) {
            *limit = r.upper(top.limit());
        }
        let queries = &self.batch.projected[q0 * d..(q0 + nq) * d];
        let tile = Tile { queries, num_dim: d, limits: &limits[..nq] };
        let mut dists: TileDists = [[0.0; LANES]; TILE_QUERIES];
        for &p in panels {
            if !tile.dists(block.panel(p, d), self.fast, &mut dists) {
                continue;
            }
            let rows = LANES.min(block.num_rows - p * LANES);
            for ((hits, row_dists), &limit) in self.hits.iter_mut().zip(&dists).zip(tile.limits) {
                for (lane, &dist) in row_dists[..rows].iter().enumerate() {
                    if within(dist, limit) {
                        hits.push(((block.first_row + p * LANES + lane) as u32, dist));
                    }
                }
            }
        }
        for (i, top) in tops.iter_mut().enumerate() {
            self.compare_exactly(q0 + i, i, &rounding[i], top)?;
        }
        Ok(())
    }

    fn compare_exactly(&mut self, q: usize, slot: usize, rounding: &Rounding, top: &mut TopK) -> Result<(), BpannError> {
        let mut hits = std::mem::take(&mut self.hits[slot]);
        let mut limit = f32::INFINITY;
        if hits.len() > top.k {
            self.singles.clear();
            self.singles.extend(hits.iter().map(|h| h.1));
            let (_, kth, _) = self.singles.select_nth_unstable_by(top.k - 1, f32::total_cmp);
            limit = rounding.upper(rounding.exact_at_most(*kth));
        }
        for &(row, single) in hits.iter().filter(|h| within(h.1, limit)) {
            if within(single, rounding.upper(top.limit())) {
                self.offer(q, row as usize, top)?;
            }
        }
        hits.clear();
        self.hits[slot] = hits;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_passes_visit_every_panel_once() {
        for (num_panels, num_passes) in [(1, 1), (127, 1), (128, 2), (2_047, 2), (2_048, 3), (5_000, 3)] {
            let passes = Pass::coarse_to_fine(num_panels);
            assert_eq!(passes.len(), num_passes, "{num_panels} panels");
            for panel in 0..num_panels {
                let visits = passes.iter().filter(|pass| pass.visits(panel)).count();
                assert_eq!(visits, 1, "panel {panel} of {num_panels}");
            }
        }
    }
}
