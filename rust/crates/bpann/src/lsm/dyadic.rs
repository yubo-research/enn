use std::io::{Read, Write};
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::BpannError;
use crate::lsm::run::io_err;

pub(crate) const ROOT_EXP: i32 = 32;
const LEVELS_PER_DIM: usize = 64;
const LOG2_CLAMP: f64 = 60.0;

#[derive(Debug)]
struct Schedule {
    dims: Vec<u8>,
    counts: Vec<u16>,
}

#[derive(Clone, Debug)]
pub(crate) struct Grid {
    log2_inv: Vec<i8>,
    schedule: Arc<Schedule>,
}

impl PartialEq for Grid {
    fn eq(&self, other: &Self) -> bool {
        self.log2_inv == other.log2_inv
    }
}

impl Eq for Grid {}

impl Schedule {
    fn build(log2_inv: &[i8]) -> Self {
        let d = log2_inv.len();
        let levels = LEVELS_PER_DIM * d;
        let mut s = vec![0u16; d];
        let mut dims = Vec::with_capacity(levels);
        let mut counts = Vec::with_capacity((levels + 1) * d);
        for _ in 0..levels {
            counts.extend_from_slice(&s);
            let scaled = |j: usize| i32::from(log2_inv[j]) - i32::from(s[j]);
            let j = (0..d).fold(0, |best, j| if scaled(j) > scaled(best) { j } else { best });
            dims.push(j as u8);
            s[j] += 1;
        }
        counts.extend_from_slice(&s);
        Self { dims, counts }
    }

    fn shared(log2_inv: &[i8]) -> Arc<Self> {
        static LAST: Mutex<Option<(Vec<i8>, Arc<Schedule>)>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((key, schedule)) = last.as_ref() {
            if key.as_slice() == log2_inv {
                return Arc::clone(schedule);
            }
        }
        let schedule = Arc::new(Self::build(log2_inv));
        *last = Some((log2_inv.to_vec(), Arc::clone(&schedule)));
        schedule
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Cell {
    pub(crate) level: u16,
    pub(crate) k: Vec<i64>,
}

impl Grid {
    pub(crate) fn from_inv_scale(inv_scale: &[f64]) -> Self {
        let q = inv_scale
            .iter()
            .map(|&s| if s > 0.0 && s.is_finite() { s.log2().round().clamp(-LOG2_CLAMP, LOG2_CLAMP) as i8 } else { 0 })
            .collect();
        Self::from_log2(q)
    }

    fn from_log2(log2_inv: Vec<i8>) -> Self {
        let schedule = Schedule::shared(&log2_inv);
        Self { log2_inv, schedule }
    }

    pub(crate) fn num_dim(&self) -> usize {
        self.log2_inv.len()
    }

    fn splits(&self, c: &Cell, j: usize) -> u32 {
        u32::from(self.schedule.counts[c.level as usize * self.num_dim() + j])
    }

    fn side(&self, c: &Cell, j: usize) -> f64 {
        2f64.powi(ROOT_EXP + 1 - self.splits(c, j) as i32)
    }

    pub(crate) fn root(&self) -> Cell {
        Cell { level: 0, k: vec![0; self.num_dim()] }
    }

    pub(crate) fn can_split(&self, c: &Cell) -> bool {
        (c.level as usize) < self.schedule.dims.len()
    }

    pub(crate) fn split_dim(&self, c: &Cell) -> usize {
        self.schedule.dims[c.level as usize] as usize
    }

    pub(crate) fn split_value(&self, c: &Cell) -> f64 {
        let j = self.split_dim(c);
        if self.splits(c, j) == 0 {
            0.0
        } else {
            (c.k[j] as f64 + 0.5) * self.side(c, j)
        }
    }

    #[inline]
    pub(crate) fn goes_left(&self, c: &Cell, x: &[f64]) -> bool {
        x[self.split_dim(c)] < self.split_value(c)
    }

    pub(crate) fn child(&self, c: &Cell, left: bool) -> Cell {
        let j = self.split_dim(c);
        let mut k = c.k.clone();
        k[j] = if self.splits(c, j) == 0 {
            if left { -1 } else { 0 }
        } else {
            2 * c.k[j] + i64::from(!left)
        };
        Cell { level: c.level + 1, k }
    }

    pub(crate) fn contains(&self, a: &Cell, b: &Cell) -> bool {
        a.level <= b.level
            && (0..a.k.len()).all(|j| {
                let (s, t) = (self.splits(a, j), self.splits(b, j));
                s == 0 || b.k[j] >> (t - s) == a.k[j]
            })
    }

    fn bounds(&self, c: &Cell, j: usize) -> (f64, f64) {
        if self.splits(c, j) == 0 {
            let r = 2f64.powi(ROOT_EXP);
            return (-r, r);
        }
        let side = self.side(c, j);
        (c.k[j] as f64 * side, (c.k[j] + 1) as f64 * side)
    }

    pub(crate) fn meets_box(&self, c: &Cell, lo: &[f64], hi: &[f64]) -> bool {
        (0..c.k.len()).all(|j| {
            let (a, b) = self.bounds(c, j);
            a <= hi[j] && lo[j] < b
        })
    }

    pub(crate) fn holds_box(&self, c: &Cell, lo: &[f64], hi: &[f64]) -> bool {
        (0..c.k.len()).all(|j| {
            let (a, b) = self.bounds(c, j);
            a <= lo[j] && hi[j] < b
        })
    }

    pub(crate) fn smallest_holding(&self, lo: &[f64], hi: &[f64]) -> Option<Cell> {
        let mut cell = self.root();
        if !self.holds_box(&cell, lo, hi) {
            return None;
        }
        while self.can_split(&cell) {
            let (dim, mid) = (self.split_dim(&cell), self.split_value(&cell));
            if hi[dim] < mid {
                cell = self.child(&cell, true);
            } else if lo[dim] >= mid {
                cell = self.child(&cell, false);
            } else {
                break;
            }
        }
        Some(cell)
    }

    pub(crate) fn common_ancestor(&self, a: &Cell, b: &Cell) -> Cell {
        let mut c = self.root();
        while c.level < a.level.min(b.level) {
            let left = self.child(&c, true);
            let next = if self.contains(&left, a) { left } else { self.child(&c, false) };
            if !self.contains(&next, b) {
                break;
            }
            c = next;
        }
        c
    }

    pub(crate) fn write_header(&self, w: &mut impl Write) -> Result<(), BpannError> {
        w.write_all(&(self.num_dim() as u16).to_le_bytes()).map_err(io_err)?;
        let bytes: Vec<u8> = self.log2_inv.iter().map(|&v| v as u8).collect();
        w.write_all(&bytes).map_err(io_err)
    }

    pub(crate) fn read_header(r: &mut impl Read) -> Result<Self, BpannError> {
        let mut b2 = [0u8; 2];
        r.read_exact(&mut b2).map_err(io_err)?;
        let mut q = vec![0u8; u16::from_le_bytes(b2) as usize];
        r.read_exact(&mut q).map_err(io_err)?;
        Ok(Self::from_log2(q.into_iter().map(|v| v as i8).collect()))
    }
}

impl Cell {
    #[cfg(test)]
    pub(crate) fn encoded_bytes(num_dim: usize) -> usize {
        2 + 8 * num_dim
    }

    pub(crate) fn write_to(&self, w: &mut impl Write) -> Result<(), BpannError> {
        w.write_all(&self.level.to_le_bytes()).map_err(io_err)?;
        for k in &self.k {
            w.write_all(&k.to_le_bytes()).map_err(io_err)?;
        }
        Ok(())
    }

    pub(crate) fn read_from(r: &mut impl Read, num_dim: usize) -> Result<Self, BpannError> {
        let mut b2 = [0u8; 2];
        r.read_exact(&mut b2).map_err(io_err)?;
        let mut k = Vec::with_capacity(num_dim);
        let mut b8 = [0u8; 8];
        for _ in 0..num_dim {
            r.read_exact(&mut b8).map_err(io_err)?;
            k.push(i64::from_le_bytes(b8));
        }
        Ok(Self { level: u16::from_le_bytes(b2), k })
    }
}

#[cfg(test)]
mod tests {
    use super::{Cell, Grid};
    use std::sync::Arc;

    fn cell_of(g: &Grid, x: &[f64], level: u16) -> Cell {
        let mut c = g.root();
        while c.level < level {
            c = g.child(&c, g.goes_left(&c, x));
        }
        c
    }

    #[test]
    fn grids_of_one_scale_share_one_split_schedule_and_compare_by_scale() {
        let a = Grid::from_inv_scale(&[1.0, 2.0, 4.0]);
        let b = Grid::from_inv_scale(&[1.1, 2.0, 3.9]);
        assert_eq!(a, b);
        assert!(Arc::ptr_eq(&a.schedule, &b.schedule));
        let c = Grid::from_inv_scale(&[8.0, 1.0, 1.0]);
        assert_ne!(a, c);
        assert_eq!((a.split_dim(&a.root()), c.split_dim(&c.root())), (2, 0));
        let rebuilt = Grid::from_inv_scale(&[1.0, 2.0, 4.0]);
        assert_eq!(rebuilt.schedule.dims, a.schedule.dims);
        assert_eq!(rebuilt.schedule.counts, a.schedule.counts);
    }

    #[test]
    fn children_partition_the_parent_at_exact_dyadic_midpoints() {
        let g = Grid::from_inv_scale(&[1.0, 1.0]);
        let root = g.root();
        assert_eq!(g.split_value(&root), 0.0);
        let r = g.child(&root, false);
        assert_eq!(r.k, vec![0, 0]);
        let r2 = g.child(&r, false);
        assert_eq!(g.split_dim(&r2), 0);
        assert_eq!(g.split_value(&r2), 2f64.powi(super::ROOT_EXP - 1));
        let deep = cell_of(&g, &[0.3, 0.7], 100);
        let (a, b) = (g.bounds(&deep, 0), g.bounds(&deep, 1));
        assert!(a.0 <= 0.3 && 0.3 < a.1 && b.0 <= 0.7 && 0.7 < b.1);
        assert!(a.1 - a.0 < 1e-3);
    }

    #[test]
    fn the_schedule_splits_the_dimension_with_the_widest_scaled_side() {
        let g = Grid::from_inv_scale(&[8.0, 1.0 / 128.0, 1.0]);
        let deep = cell_of(&g, &[0.3, 0.7, 0.4], 152);
        let sides: Vec<f64> = (0..3).map(|j| g.bounds(&deep, j)).map(|(a, b)| b - a).collect();
        assert!((sides[2] / sides[0] - 8.0).abs() < 1e-9, "{sides:?}");
        assert!((sides[1] / sides[2] - 128.0).abs() < 1e-9, "{sides:?}");
        assert_eq!(Grid::from_inv_scale(&[8.3, 0.0079, 1.1]), g);
    }

    #[test]
    fn containment_follows_ancestry_and_ancestors_are_common() {
        let g = Grid::from_inv_scale(&[1.0, 2.0]);
        let a = cell_of(&g, &[0.3, 0.7], 90);
        let b = cell_of(&g, &[0.31, 0.7], 90);
        let c = cell_of(&g, &[-0.3, 0.7], 90);
        for lvl in 0..90 {
            assert!(g.contains(&cell_of(&g, &[0.3, 0.7], lvl), &a));
        }
        assert!(!g.contains(&a, &cell_of(&g, &[0.3, 0.7], 40)));
        let ab = g.common_ancestor(&a, &b);
        assert!(g.contains(&ab, &a) && g.contains(&ab, &b));
        for side in [true, false] {
            let ch = g.child(&ab, side);
            assert!(!g.contains(&ch, &a) || !g.contains(&ch, &b));
        }
        assert!(g.common_ancestor(&a, &c).level <= 1);
    }

    #[test]
    fn smallest_holding_box_is_the_deepest_cell_containing_it() {
        let g = Grid::from_inv_scale(&[1.0, 1.0]);
        let (lo, hi) = ([0.26, 0.6], [0.49, 0.9]);
        let c = g.smallest_holding(&lo, &hi).unwrap();
        assert!(g.holds_box(&c, &lo, &hi));
        assert!(!g.holds_box(&g.child(&c, true), &lo, &hi) && !g.holds_box(&g.child(&c, false), &lo, &hi));
        assert!(g.smallest_holding(&[0.0, 0.0], &[1e12, 1.0]).is_none());
    }

    #[test]
    fn cells_and_grids_round_trip_through_bytes() {
        let g = Grid::from_inv_scale(&[0.5, 3.0, 9.0]);
        let c = cell_of(&g, &[0.3, -0.7, 5.0], 77);
        let mut buf = Vec::new();
        g.write_header(&mut buf).unwrap();
        c.write_to(&mut buf).unwrap();
        assert_eq!(buf.len(), 2 + 3 + Cell::encoded_bytes(3));
        let mut r = buf.as_slice();
        assert_eq!(Grid::read_header(&mut r).unwrap(), g);
        assert_eq!(Cell::read_from(&mut r, 3).unwrap(), c);
    }
}
