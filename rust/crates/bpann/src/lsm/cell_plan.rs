use crate::error::BpannError;
use crate::lsm::sample_tree::{DyadicTarget, SampleTree};
use crate::lsm::build::build_in_mem_rec;
use crate::lsm::cell_dir::DirWriter;
use crate::lsm::cell_emit::{emit, Emit, CELL_ROWS};
use crate::lsm::dyadic::Cell;
use crate::lsm::run;
use crate::lsm::cell_merge::CellMerge;
use crate::lsm::dyadic::Grid;
use crate::lsm::leaf::RowBatch;
use crate::lsm::output::OutputWriter;
use crate::lsm::run::LsmRun;

const DYADIC_BUCKETS_TARGET: usize = 4_096;
const DYADIC_DEPTH_SLACK: f64 = 6.0;

pub(crate) fn cell_merge(
    runs: &[LsmRun],
    out: &OutputWriter,
    inv_scale: &[f64],
) -> Result<Option<CellMerge>, BpannError> {
    CellMerge::open(runs, out, Grid::from_inv_scale(inv_scale))
}

pub(crate) struct SmallCells {
    grid: Grid,
    cover: Cell,
}

impl SmallCells {
    pub(crate) fn plan(
        runs: &[LsmRun],
        out: &OutputWriter,
        inv_scale: &[f64],
    ) -> Result<(Option<Box<Self>>, Option<DirWriter>), BpannError> {
        let grid = Grid::from_inv_scale(inv_scale);
        let (lo, hi) = run::runs_box(runs, out.layout.num_dim);
        let Some(cover) = grid.smallest_holding(&lo, &hi) else {
            return Ok((None, None));
        };
        let dir = DirWriter::create(&run::cells_path(out.path_nodes()), &grid)?;
        Ok((Some(Box::new(Self { grid, cover })), Some(dir)))
    }

    pub(crate) fn build(
        cells: Option<&Self>,
        dir: Option<&mut DirWriter>,
        batch: &RowBatch,
        inv_scale: &[f64],
        out: &mut OutputWriter,
    ) -> Result<u32, BpannError> {
        let mut idx: Vec<usize> = (0..batch.len()).collect();
        match (cells, dir) {
            (Some(c), Some(dir)) if !batch.is_empty() => {
                let emitted = emit(&c.grid, &c.cover, batch, &mut idx, &mut Emit { inv_scale, out, dir })?;
                Ok(emitted.expect("a non-empty cell emits a subtree"))
            }
            _ => build_in_mem_rec(batch, &mut idx, inv_scale, out),
        }
    }
}

pub(crate) fn dyadic_tree(
    runs: &[LsmRun],
    sample: &RowBatch,
    total_rows: usize,
    inv_scale: &[f64],
) -> Option<SampleTree> {
    if sample.is_empty() {
        return None;
    }
    let d = sample.num_dim;
    let (lo, hi) = run::runs_box(runs, d);
    let grid = Grid::from_inv_scale(inv_scale);
    let cover = grid.smallest_holding(&lo, &hi)?;
    let mem_target = crate::lsm::profile::in_mem_build_rows(d, sample.num_metrics) / 4;
    let floor_rows = CELL_ROWS.min(mem_target.max(1));
    let target = DyadicTarget {
        rows_per_sample: total_rows as f64 / sample.len() as f64,
        bucket_rows: floor_rows.max(total_rows / DYADIC_BUCKETS_TARGET) as f64,
        lo: &lo,
        hi: &hi,
    };
    let tree = SampleTree::build_dyadic(sample, grid, cover, &target);
    let unskewed = tree.max_bucket_samples() * 2 <= sample.len();
    (unskewed && balanced_enough(&tree, sample.len(), d)).then_some(tree)
}

fn balanced_enough(tree: &SampleTree, sample_len: usize, num_dim: usize) -> bool {
    let balanced = (tree.num_buckets().max(1) as f64).log2();
    tree.mean_sample_depth(sample_len) <= balanced + num_dim.min(64) as f64 + DYADIC_DEPTH_SLACK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsm::sample_tree::DyadicTarget;

    fn sample(n: usize, d: usize, dense: f64, radius: f64) -> RowBatch {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut b = RowBatch::with_capacity(d, 1, n);
        for i in 0..n {
            let in_ball = next() < dense;
            let x: Vec<f64> = (0..d).map(|_| if in_ball { 0.37 + radius * (next() - 0.5) } else { next() }).collect();
            b.push(i as u32, &x, &[0.0]);
        }
        b
    }

    fn accepted(dense: f64, radius: f64, total: f64) -> bool {
        let d = 10;
        let s = sample(16_384, d, dense, radius);
        let (lo, hi) = (vec![0.0; d], vec![1.0; d]);
        let grid = Grid::from_inv_scale(&vec![1.0; d]);
        let cover = grid.smallest_holding(&lo, &hi).unwrap();
        let bucket_rows = CELL_ROWS.max(total as usize / DYADIC_BUCKETS_TARGET) as f64;
        let t = DyadicTarget { rows_per_sample: total / 16_384.0, bucket_rows, lo: &lo, hi: &hi };
        balanced_enough(&SampleTree::build_dyadic(&s, grid, cover, &t), s.len(), d)
    }

    #[test]
    fn uniform_data_keeps_cell_aligned_runs() {
        for total in [1e6, 1e7, 1e8] {
            assert!(accepted(0.0, 1.0, total));
        }
    }

    #[test]
    fn a_dense_cluster_keeps_cell_aligned_runs() {
        for total in [1e6, 1e7, 1e8] {
            assert!(accepted(0.7, 0.01, total));
            assert!(accepted(0.95, 0.001, total));
        }
    }

    #[test]
    fn scale_free_rows_fall_back_to_median_splits() {
        let d = 10;
        let u = sample(16_384 * 2, 1, 0.0, 1.0);
        let mut s = RowBatch::with_capacity(d, 1, 16_384);
        for i in 0..16_384 {
            let x: Vec<f64> = (0..d).map(|j| 0.5f64.powf(40.0 * u.x_row((i * d + j) % u.len())[0])).collect();
            s.push(i as u32, &x, &[0.0]);
        }
        let (lo, hi) = (vec![0.0; d], vec![1.0; d]);
        let grid = Grid::from_inv_scale(&vec![1.0; d]);
        let cover = grid.smallest_holding(&lo, &hi).unwrap();
        let t = DyadicTarget { rows_per_sample: 1e8 / 16_384.0, bucket_rows: CELL_ROWS as f64, lo: &lo, hi: &hi };
        assert!(!balanced_enough(&SampleTree::build_dyadic(&s, grid, cover, &t), s.len(), d));
    }

    #[test]
    fn high_dim_negative_boundary_keeps_cell_aligned_runs() {
        let d = 1_000;
        let s = sample(2_048, d, 0.0, 1.0);
        let mut lo = vec![0.0; d];
        let hi = vec![1.0; d];
        lo[883] = -1.8e-8;
        let mut inv = vec![0.125; d];
        inv[0] = 128.0;
        inv[1] = 64.0;
        inv[2] = 32.0;
        inv[3] = 32.0;
        inv[4] = 16.0;
        let grid = Grid::from_inv_scale(&inv);
        let cover = grid.smallest_holding(&lo, &hi).unwrap();
        let t = DyadicTarget { rows_per_sample: 2.0, bucket_rows: 512.0, lo: &lo, hi: &hi };
        let tree = SampleTree::build_dyadic(&s, grid, cover, &t);
        assert!(tree.max_bucket_samples() * 2 <= s.len());
        assert!(balanced_enough(&tree, s.len(), d));
    }
}
