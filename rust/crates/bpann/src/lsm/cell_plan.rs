use crate::error::BpannError;
use crate::lsm::sample_tree::{DyadicTarget, SampleTree};
use crate::lsm::cell_emit::CELL_ROWS;
use crate::lsm::cell_merge::CellMerge;
use crate::lsm::dyadic::Grid;
use crate::lsm::leaf::RowBatch;
use crate::lsm::output::OutputWriter;
use crate::lsm::profile::LsmProfile;
use crate::lsm::run::LsmRun;

const DYADIC_BUCKETS_TARGET: usize = 4_096;
const DYADIC_DEPTH_SLACK: f64 = 6.0;

pub(crate) fn cell_merge(
    profile: LsmProfile,
    runs: &[LsmRun],
    out: &OutputWriter,
    inv_scale: &[f64],
) -> Result<Option<CellMerge>, BpannError> {
    if !profile.cell_aligned() {
        return Ok(None);
    }
    CellMerge::open(runs, out, Grid::from_inv_scale(inv_scale))
}

pub(crate) fn dyadic_tree(
    profile: LsmProfile,
    runs: &[LsmRun],
    sample: &RowBatch,
    total_rows: usize,
    inv_scale: &[f64],
) -> Option<SampleTree> {
    if !profile.cell_aligned() || sample.is_empty() {
        return None;
    }
    let d = sample.num_dim;
    let mut lo = vec![f64::INFINITY; d];
    let mut hi = vec![f64::NEG_INFINITY; d];
    for run in runs.iter().filter(|r| r.num_rows > 0) {
        for j in 0..d {
            lo[j] = lo[j].min(run.bbox_min[j]);
            hi[j] = hi[j].max(run.bbox_max[j]);
        }
    }
    let grid = Grid::from_inv_scale(inv_scale);
    let cover = grid.smallest_holding(&lo, &hi)?;
    let target = DyadicTarget {
        rows_per_sample: total_rows as f64 / sample.len() as f64,
        bucket_rows: CELL_ROWS.max(total_rows / DYADIC_BUCKETS_TARGET) as f64,
        lo: &lo,
        hi: &hi,
    };
    let tree = SampleTree::build_dyadic(sample, grid, cover, &target);
    balanced_enough(&tree, sample.len(), d).then_some(tree)
}

fn balanced_enough(tree: &SampleTree, sample_len: usize, num_dim: usize) -> bool {
    let balanced = (tree.num_buckets().max(1) as f64).log2();
    tree.mean_sample_depth(sample_len) <= balanced + num_dim as f64 + DYADIC_DEPTH_SLACK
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
    fn a_dense_cluster_falls_back_to_median_splits() {
        for total in [1e6, 1e7, 1e8] {
            assert!(!accepted(0.7, 0.01, total));
            assert!(!accepted(0.95, 0.001, total));
        }
    }
}
