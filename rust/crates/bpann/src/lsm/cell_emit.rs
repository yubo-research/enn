use crate::error::BpannError;
use crate::lsm::build::build_in_mem_rec;
use crate::lsm::cell_dir::{DirEntry, DirWriter};
use crate::lsm::dyadic::{Cell, Grid};
use crate::lsm::leaf::{extend_bbox, RowBatch};
use crate::lsm::output::OutputWriter;
use crate::lsm::profile::{in_mem_build_rows, FAN_IN};
use crate::lsm::run::KdNode;

pub(crate) const CELL_ROWS: usize = 16_384;
pub(crate) const HELD_UNITS: usize = 1;

pub(crate) const fn cell_unit_rows(num_dim: usize, num_metrics: usize) -> usize {
    in_mem_build_rows(num_dim, num_metrics)
}

pub(crate) const fn cell_rows(num_dim: usize, num_metrics: usize) -> usize {
    let held = HELD_UNITS * cell_unit_rows(num_dim, num_metrics) / FAN_IN;
    if held < CELL_ROWS {
        held
    } else {
        CELL_ROWS
    }
}

pub(crate) fn split_rows(grid: &Grid, mut rows: RowBatch, cell: &Cell) -> (RowBatch, RowBatch) {
    let (dim, value) = (grid.split_dim(cell), grid.split_value(cell));
    let right = rows.split_off_where(|x| x[dim] < value);
    (rows, right)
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

enum EmitFrame {
    Enter { start: usize, end: usize },
    Retreat(u32),
    Right { dim: u16, split: f64, r_start: usize, r_end: usize },
    FinishJoin { dim: u16, split: f64, left: Option<u32> },
}

pub(crate) fn emit(grid: &Grid, cell: &Cell, batch: &RowBatch, idx: &mut [usize], e: &mut Emit<'_>) -> Result<Option<u32>, BpannError> {
    if idx.is_empty() {
        return Ok(None);
    }
    let max_cell_rows = cell_rows(batch.num_dim, batch.num_metrics);
    let d = batch.num_dim;
    let mut cur = cell.clone();
    let mut lo = vec![f64::INFINITY; d];
    let mut hi = vec![f64::NEG_INFINITY; d];
    let mut stack = vec![EmitFrame::Enter { start: 0, end: idx.len() }];
    let mut results: Vec<Option<u32>> = Vec::new();
    while let Some(frame) = stack.pop() {
        match frame {
            EmitFrame::Enter { start, end } => {
                if start == end {
                    results.push(None);
                    continue;
                }
                if end - start <= max_cell_rows || !grid.can_split(&cur) {
                    let leaf_start = e.out.num_leaves();
                    let root = build_in_mem_rec(batch, &mut idx[start..end], e.inv_scale, e.out)?;
                    let leaves = e.out.num_leaves() - leaf_start;
                    e.dir.push(&DirEntry { cell: cur.clone(), leaf_start, leaves, rows: (end - start) as u64 })?;
                    results.push(Some(root));
                    continue;
                }
                let rel_mid = partition_by(&mut idx[start..end], |i| grid.goes_left(&cur, batch.x_row(i)));
                let mid = start + rel_mid;
                if mid == start || mid == end {
                    let prev_level = cur.level;
                    lo.fill(f64::INFINITY);
                    hi.fill(f64::NEG_INFINITY);
                    extend_bbox(batch, &idx[start..end], &mut lo, &mut hi);
                    grid.advance_child(&mut cur, mid == end);
                    cur = grid.descend_holding(cur, &lo, &hi);
                    stack.push(EmitFrame::Retreat(cur.level - prev_level));
                    stack.push(EmitFrame::Enter { start, end });
                } else {
                    let dim = grid.split_dim(&cur) as u16;
                    let split = grid.split_value(&cur);
                    grid.advance_child(&mut cur, true);
                    stack.push(EmitFrame::Right { dim, split, r_start: mid, r_end: end });
                    stack.push(EmitFrame::Enter { start, end: mid });
                }
            }
            EmitFrame::Retreat(steps) => {
                for _ in 0..steps {
                    grid.retreat_child(&mut cur);
                }
            }
            EmitFrame::Right { dim, split, r_start, r_end } => {
                let left = results.pop().expect("left emit result");
                grid.retreat_child(&mut cur);
                grid.advance_child(&mut cur, false);
                stack.push(EmitFrame::FinishJoin { dim, split, left });
                stack.push(EmitFrame::Enter { start: r_start, end: r_end });
            }
            EmitFrame::FinishJoin { dim, split, left } => {
                let right = results.pop().expect("right emit result");
                grid.retreat_child(&mut cur);
                let joined = match (left, right) {
                    (Some(l), Some(r)) => Some(e.out.push_node(KdNode { split_val: split, left: l, right: r, dim, _pad: 0 })?),
                    (one, None) | (None, one) => one,
                };
                results.push(joined);
            }
        }
    }
    Ok(results.pop().unwrap_or(None))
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
