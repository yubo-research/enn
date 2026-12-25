use std::io::{Read, Write};
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::BpannError;
use crate::lsm::run::io_err;

pub(crate) const ROOT_EXP: i32 = 32;
const LEVELS_PER_DIM: usize = 64;
const LOG2_CLAMP: f64 = 60.0;

#[derive(Debug)]
struct Schedule {
    d: usize,
    levels: usize,
    max_q: i32,
    min_q: i32,
    layer_start: Vec<usize>,
    prefix_dims: Vec<u32>,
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
        if d == 0 {
            return Self {
                d: 0,
                levels: 0,
                max_q: 0,
                min_q: 0,
                layer_start: vec![0],
                prefix_dims: Vec::new(),
            };
        }
        let max_q = i32::from(*log2_inv.iter().max().unwrap());
        let min_q = i32::from(*log2_inv.iter().min().unwrap());
        let mut layer_start = Vec::with_capacity((max_q - min_q) as usize + 1);
        layer_start.push(0);
        let mut prefix_dims = Vec::new();
        for p in (min_q + 1..=max_q).rev() {
            if prefix_dims.len() == levels {
                break;
            }
            for (j, &q) in log2_inv.iter().enumerate() {
                if i32::from(q) >= p {
                    prefix_dims.push(j as u32);
                    if prefix_dims.len() == levels {
                        break;
                    }
                }
            }
            layer_start.push(prefix_dims.len());
        }
        Self {
            d,
            levels,
            max_q,
            min_q,
            layer_start,
            prefix_dims,
        }
    }

    #[inline]
    fn state_at(&self, level: usize) -> (i32, usize) {
        let prefix_len = self.prefix_dims.len();
        if level < prefix_len {
            let r = self.layer_start.partition_point(|&s| s <= level) - 1;
            (self.max_q - r as i32, self.prefix_dims[level] as usize)
        } else if prefix_len == self.levels && self.levels > 0 {
            let r = self.layer_start.len() - 2;
            let last_dim = self.prefix_dims[prefix_len - 1] as usize;
            (self.max_q - r as i32, last_dim + 1)
        } else {
            let rem = level - prefix_len;
            match rem.checked_div(self.d) {
                Some(q) => (self.min_q - q as i32, rem % self.d),
                None => (0, 0),
            }
        }
    }

    #[inline]
    fn split_dim_at(&self, level: usize) -> usize {
        if level < self.prefix_dims.len() {
            self.prefix_dims[level] as usize
        } else {
            (level - self.prefix_dims.len()) % self.d
        }
    }

    #[inline]
    fn splits_for_state(log2_inv: &[i8], state: (i32, usize), j: usize) -> u32 {
        let (p, cur_dim) = state;
        let q = i32::from(log2_inv[j]);
        if q < p {
            0
        } else {
            ((q - p) + i32::from(j < cur_dim)) as u32
        }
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

fn grid_exponent(inv_scale: f64) -> i8 {
    if inv_scale > 0.0 && inv_scale.is_finite() {
        inv_scale.log2().round().clamp(-LOG2_CLAMP, LOG2_CLAMP) as i8
    } else {
        0
    }
}

pub(crate) fn scales_share_a_grid(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(&p, &q)| p.to_bits() == q.to_bits() || grid_exponent(p) == grid_exponent(q))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Cell {
    pub(crate) level: u32,
    pub(crate) k: Vec<i64>,
}

impl Grid {
    pub(crate) fn from_inv_scale(inv_scale: &[f64]) -> Self {
        Self::from_log2(inv_scale.iter().map(|&s| grid_exponent(s)).collect())
    }

    fn from_log2(log2_inv: Vec<i8>) -> Self {
        let schedule = Schedule::shared(&log2_inv);
        Self { log2_inv, schedule }
    }

    pub(crate) fn num_dim(&self) -> usize {
        self.log2_inv.len()
    }

    pub(crate) fn max_levels(&self) -> usize {
        self.schedule.levels
    }

    #[inline]
    fn splits(&self, c: &Cell, j: usize) -> u32 {
        Schedule::splits_for_state(&self.log2_inv, self.schedule.state_at(c.level as usize), j)
    }

    fn side(&self, c: &Cell, j: usize) -> f64 {
        2f64.powi(ROOT_EXP + 1 - self.splits(c, j) as i32)
    }

    pub(crate) fn root(&self) -> Cell {
        Cell { level: 0, k: vec![0; self.num_dim()] }
    }

    pub(crate) fn can_split(&self, c: &Cell) -> bool {
        (c.level as usize) < self.schedule.levels
    }

    #[inline]
    pub(crate) fn split_dim(&self, c: &Cell) -> usize {
        self.schedule.split_dim_at(c.level as usize)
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

    pub(crate) fn advance_child(&self, c: &mut Cell, left: bool) {
        let j = self.split_dim(c);
        c.k[j] = if self.splits(c, j) == 0 {
            if left { -1 } else { 0 }
        } else {
            2 * c.k[j] + i64::from(!left)
        };
        c.level += 1;
    }

    pub(crate) fn retreat_child(&self, c: &mut Cell) {
        debug_assert!(c.level > 0);
        c.level -= 1;
        let j = self.split_dim(c);
        if self.splits(c, j) == 0 {
            c.k[j] = 0;
        } else {
            c.k[j] >>= 1;
        }
    }

    #[cfg(test)]
    pub(crate) fn child(&self, c: &Cell, left: bool) -> Cell {
        let mut out = c.clone();
        self.advance_child(&mut out, left);
        out
    }

    pub(crate) fn contains(&self, a: &Cell, b: &Cell) -> bool {
        if a.level > b.level {
            return false;
        }
        let sa = self.schedule.state_at(a.level as usize);
        let sb = self.schedule.state_at(b.level as usize);
        (0..a.k.len()).all(|j| {
            let s = Schedule::splits_for_state(&self.log2_inv, sa, j);
            let t = Schedule::splits_for_state(&self.log2_inv, sb, j);
            s == 0 || b.k[j] >> (t - s) == a.k[j]
        })
    }

    fn bounds_for(&self, state: (i32, usize), c: &Cell, j: usize) -> (f64, f64) {
        let s = Schedule::splits_for_state(&self.log2_inv, state, j);
        if s == 0 {
            let r = 2f64.powi(ROOT_EXP);
            return (-r, r);
        }
        let side = 2f64.powi(ROOT_EXP + 1 - s as i32);
        (c.k[j] as f64 * side, (c.k[j] + 1) as f64 * side)
    }

    #[cfg(test)]
    fn bounds(&self, c: &Cell, j: usize) -> (f64, f64) {
        self.bounds_for(self.schedule.state_at(c.level as usize), c, j)
    }

    #[cfg(test)]
    pub(crate) fn meets_box(&self, c: &Cell, lo: &[f64], hi: &[f64]) -> bool {
        let st = self.schedule.state_at(c.level as usize);
        (0..c.k.len()).all(|j| {
            let (a, b) = self.bounds_for(st, c, j);
            a <= hi[j] && lo[j] < b
        })
    }

    pub(crate) fn holds_box(&self, c: &Cell, lo: &[f64], hi: &[f64]) -> bool {
        let st = self.schedule.state_at(c.level as usize);
        (0..c.k.len()).all(|j| {
            let (a, b) = self.bounds_for(st, c, j);
            a <= lo[j] && hi[j] < b
        })
    }

    pub(crate) fn descend_holding(&self, mut cell: Cell, lo: &[f64], hi: &[f64]) -> Cell {
        while self.can_split(&cell) {
            let (dim, mid) = (self.split_dim(&cell), self.split_value(&cell));
            if hi[dim] < mid {
                self.advance_child(&mut cell, true);
            } else if lo[dim] >= mid {
                self.advance_child(&mut cell, false);
            } else {
                break;
            }
        }
        cell
    }

    pub(crate) fn smallest_holding(&self, lo: &[f64], hi: &[f64]) -> Option<Cell> {
        let cell = self.root();
        if !self.holds_box(&cell, lo, hi) {
            return None;
        }
        Some(self.descend_holding(cell, lo, hi))
    }

    pub(crate) fn common_ancestor(&self, a: &Cell, b: &Cell) -> Cell {
        let d = self.num_dim();
        let sa = self.schedule.state_at(a.level as usize);
        let sb = self.schedule.state_at(b.level as usize);
        let common_s: Vec<u32> = (0..d)
            .map(|j| {
                let ta = Schedule::splits_for_state(&self.log2_inv, sa, j);
                let tb = Schedule::splits_for_state(&self.log2_inv, sb, j);
                let tm = ta.min(tb);
                if tm == 0 {
                    return 0;
                }
                let ka = a.k[j] >> (ta - tm);
                let kb = b.k[j] >> (tb - tm);
                let diff = (ka ^ kb) as u64;
                if diff == 0 {
                    tm
                } else {
                    tm.saturating_sub(64 - diff.leading_zeros())
                }
            })
            .collect();
        let (mut lo, mut hi) = (0usize, a.level.min(b.level) as usize);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let sm = self.schedule.state_at(mid);
            if (0..d).all(|j| Schedule::splits_for_state(&self.log2_inv, sm, j) <= common_s[j]) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let sc = self.schedule.state_at(lo);
        let k = (0..d)
            .map(|j| {
                let s = Schedule::splits_for_state(&self.log2_inv, sc, j);
                let ta = Schedule::splits_for_state(&self.log2_inv, sa, j);
                if s == 0 { 0 } else { a.k[j] >> (ta - s) }
            })
            .collect();
        Cell { level: lo as u32, k }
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
        4 + 8 * num_dim
    }

    pub(crate) fn write_to(&self, w: &mut impl Write) -> Result<(), BpannError> {
        w.write_all(&self.level.to_le_bytes()).map_err(io_err)?;
        for k in &self.k {
            w.write_all(&k.to_le_bytes()).map_err(io_err)?;
        }
        Ok(())
    }

    pub(crate) fn read_from(r: &mut impl Read, num_dim: usize) -> Result<Self, BpannError> {
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4).map_err(io_err)?;
        let mut k = Vec::with_capacity(num_dim);
        let mut b8 = [0u8; 8];
        for _ in 0..num_dim {
            r.read_exact(&mut b8).map_err(io_err)?;
            k.push(i64::from_le_bytes(b8));
        }
        Ok(Self { level: u32::from_le_bytes(b4), k })
    }
}

#[cfg(test)]
mod tests {
    use super::{scales_share_a_grid, Cell, Grid, Schedule, LEVELS_PER_DIM};
    use std::sync::Arc;

    fn cell_of(g: &Grid, x: &[f64], level: u32) -> Cell {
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
        assert_eq!(rebuilt.schedule.prefix_dims, a.schedule.prefix_dims);
        assert_eq!(rebuilt.schedule.layer_start, a.schedule.layer_start);
    }

    #[test]
    fn scales_share_a_grid_exactly_when_their_grids_are_equal() {
        let edge = std::f64::consts::SQRT_2;
        let below = f64::from_bits(edge.to_bits() - 1);
        let above = f64::from_bits(edge.to_bits() + 1);
        let values = [
            1.0, 1.1, below, edge, above, 2.0, 0.5, 0.0, -0.0, -3.0, 1e-300, 1e-30, 1e30, 1e300,
            f64::MIN_POSITIVE, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        for &p in &values {
            for &q in &values {
                for (a, b) in [([p, 1.0], [q, 1.0]), ([1.0, p], [1.0, q]), ([p, q], [q, p])] {
                    let same_grid = Grid::from_inv_scale(&a) == Grid::from_inv_scale(&b);
                    assert_eq!(scales_share_a_grid(&a, &b), same_grid, "{a:?} {b:?}");
                }
            }
        }
        assert!(!scales_share_a_grid(&[below], &[above]));
        assert!(scales_share_a_grid(&[], &[]));
        assert!(!scales_share_a_grid(&[1.0], &[1.0, 1.0]));
    }

    #[test]
    fn compact_schedule_matches_naive_greedy_and_handles_high_dim() {
        let cases: Vec<Vec<i8>> = vec![
            vec![0, 0, 0, 0],
            vec![3, 0, 1, -2],
            vec![60, -60],
            vec![60, 60, 60, 60, 60, 60, 60, 60, 60, -60],
        ];
        for q in cases {
            let d = q.len();
            let levels = LEVELS_PER_DIM * d;
            let sched = Schedule::build(&q);
            let mut s = vec![0u32; d];
            for lvl in 0..levels {
                let st = sched.state_at(lvl);
                for (j, &sj) in s.iter().enumerate() {
                    assert_eq!(Schedule::splits_for_state(&q, st, j), sj, "q={q:?} lvl={lvl} j={j}");
                }
                let scaled = |j: usize| i32::from(q[j]) - s[j] as i32;
                let want = (0..d).fold(0, |best, j| if scaled(j) > scaled(best) { j } else { best });
                assert_eq!(sched.split_dim_at(lvl), want, "q={q:?} lvl={lvl}");
                s[want] += 1;
            }
            let st_end = sched.state_at(levels);
            for (j, &sj) in s.iter().enumerate() {
                assert_eq!(Schedule::splits_for_state(&q, st_end, j), sj, "end q={q:?} j={j}");
            }
        }
        let mut inv_hi = vec![1.0; 1_000];
        inv_hi[0] = 16.0;
        inv_hi[512] = 8.0;
        inv_hi[999] = 32.0;
        let g = Grid::from_inv_scale(&inv_hi);
        assert_eq!(g.split_dim(&g.root()), 999);
        let lo = vec![0.0; 1_000];
        let hi = vec![1.0; 1_000];
        let cover = g.smallest_holding(&lo, &hi).unwrap();
        assert!(cover.level > 25_000);
        assert!(g.holds_box(&cover, &lo, &hi));
        let left = g.child(&cover, true);
        let right = g.child(&cover, false);
        assert_eq!(g.common_ancestor(&left, &right), cover);
        assert_eq!(g.common_ancestor(&left, &left), left);
        let mut cursor = g.root();
        let mut history = vec![cursor.clone()];
        for (i, left_step) in [true, false, true, true, false, false, true].into_iter().enumerate() {
            let _ = i;
            g.advance_child(&mut cursor, left_step);
            history.push(cursor.clone());
        }
        while let Some(prev) = history.pop() {
            assert_eq!(cursor, prev);
            if cursor.level > 0 {
                g.retreat_child(&mut cursor);
            }
        }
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
