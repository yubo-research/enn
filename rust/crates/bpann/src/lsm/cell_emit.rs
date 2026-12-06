use crate::error::BpannError;
use crate::lsm::build::build_in_mem_rec;
use crate::lsm::cell_dir::{DirEntry, DirWriter};
use crate::lsm::dyadic::{Cell, Grid};
use crate::lsm::leaf::RowBatch;
use crate::lsm::output::OutputWriter;
use crate::lsm::profile::{in_mem_build_rows, FAN_IN};
use crate::lsm::run::KdNode;

pub(crate) const CELL_ROWS: usize = 16_384;
pub(crate) const HELD_UNITS: usize = 2;

pub(crate) const fn cell_rows(num_dim: usize, num_metrics: usize) -> usize {
    let held = HELD_UNITS * in_mem_build_rows(num_dim, num_metrics) / FAN_IN;
    if held < CELL_ROWS {
        held
    } else {
        CELL_ROWS
    }
}

pub(crate) fn split_rows(grid: &Grid, rows: &RowBatch, cell: &Cell) -> (RowBatch, RowBatch) {
    let (d, m) = (rows.num_dim, rows.num_metrics);
    let mut left = RowBatch::with_capacity(d, m, 0);
    let mut right = RowBatch::with_capacity(d, m, 0);
    for i in 0..rows.len() {
        let side = if grid.goes_left(cell, rows.x_row(i)) { &mut left } else { &mut right };
        side.push(rows.ids[i], rows.x_row(i), rows.y_row(i));
    }
    (left, right)
}

fn partition_by(idx: &mut [usize], left: impl Fn(usize) -> bool) -> usize {
    let mut mid = 0;
    for i in 0..idx.len() {
        if left(idx[i]) {
            idx.swap(i, mid);
            mid += 1;
        }
    }
    mid
}

pub(crate) fn join(
    grid: &Grid,
    cell: &Cell,
    l: Option<u32>,
    r: Option<u32>,
    out: &mut OutputWriter,
) -> Result<Option<u32>, BpannError> {
    match (l, r) {
        (Some(left), Some(right)) => Ok(Some(out.push_node(KdNode {
            split_val: grid.split_value(cell),
            left,
            right,
            dim: grid.split_dim(cell) as u16,
            _pad: 0,
        })?)),
        (one, None) | (None, one) => Ok(one),
    }
}

pub(crate) struct Emit<'a> {
    pub(crate) inv_scale: &'a [f64],
    pub(crate) out: &'a mut OutputWriter,
    pub(crate) dir: &'a mut DirWriter,
}

pub(crate) fn emit(grid: &Grid, cell: &Cell, batch: &RowBatch, idx: &mut [usize], e: &mut Emit<'_>) -> Result<Option<u32>, BpannError> {
    if idx.is_empty() {
        return Ok(None);
    }
    if idx.len() <= cell_rows(batch.num_dim, batch.num_metrics) || !grid.can_split(cell) {
        let leaf_start = e.out.num_leaves();
        let root = build_in_mem_rec(batch, idx, e.inv_scale, e.out)?;
        let leaves = e.out.num_leaves() - leaf_start;
        e.dir.push(&DirEntry { cell: cell.clone(), leaf_start, leaves, rows: idx.len() as u64 })?;
        return Ok(Some(root));
    }
    let mid = partition_by(idx, |i| grid.goes_left(cell, batch.x_row(i)));
    let (l, r) = idx.split_at_mut(mid);
    let left = emit(grid, &grid.child(cell, true), batch, l, e)?;
    let right = emit(grid, &grid.child(cell, false), batch, r, e)?;
    join(grid, cell, left, right, e.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_merge_of_fan_in_runs_holds_its_worst_cells_in_memory() {
        assert_eq!(cell_rows(10, 1), CELL_ROWS);
        for (d, m) in [(1, 1), (10, 1), (100, 1), (1_000, 1), (100, 8)] {
            assert!(FAN_IN * cell_rows(d, m) <= HELD_UNITS * in_mem_build_rows(d, m));
        }
        assert!(cell_rows(100, 1) < CELL_ROWS);
    }
}
