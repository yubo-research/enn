use super::lsm_run::FANOUT;

const PIVOT_SAMPLE: usize = 32;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Layout<'a> {
    pub d: usize,
    pub per: usize,
    pub scale: &'a [f64],
    pub axis: bool,
}

pub(crate) fn cut_point(off: u64, n: u64, per: usize) -> Option<u64> {
    let per = per.max(1) as u64;
    let end = off + n;
    let margin = (n / 4).max(1);
    let (a, b) = (off + margin, end.saturating_sub(margin));
    let mid2 = 2 * off + n;
    let nearest = |u: u64, lo: u64, hi: u64| -> Option<u64> {
        let first = lo.div_ceil(u) * u;
        if first > hi {
            return None;
        }
        let last = hi / u * u;
        let c = ((mid2 / 2) / u * u).clamp(first, last);
        let c2 = (c + u).min(last);
        Some(if (2 * c2).abs_diff(mid2) < (2 * c).abs_diff(mid2) { c2 } else { c })
    };
    let mut u = per;
    let mut best = nearest(u, a, b);
    while best.is_some() {
        let next = u.saturating_mul(FANOUT as u64);
        match nearest(next, a, b) {
            Some(c) if next > u => {
                best = Some(c);
                u = next;
            }
            _ => break,
        }
    }
    best.or_else(|| nearest(per, off + 1, end - 1)).map(|c| c - off)
}

impl Layout<'_> {
    fn z(&self, x: &[f64], i: usize, j: usize) -> f64 {
        x[i * self.d + j] / self.scale[j]
    }

    fn dist2(&self, x: &[f64], a: usize, b: usize) -> f64 {
        (0..self.d).map(|j| (self.z(x, a, j) - self.z(x, b, j)).powi(2)).sum()
    }

    pub(crate) fn direction(&self, x: &[f64], idx: &[usize]) -> Vec<f64> {
        let step = idx.len().div_ceil(PIVOT_SAMPLE).max(1);
        let sample: Vec<usize> = idx.iter().step_by(step).copied().collect();
        let mut u = vec![0.0; self.d];
        if self.axis {
            let var = |j: usize| {
                let m = sample.iter().map(|&i| self.z(x, i, j)).sum::<f64>() / sample.len() as f64;
                sample.iter().map(|&i| (self.z(x, i, j) - m).powi(2)).sum::<f64>()
            };
            let best = (0..self.d).max_by(|&a, &b| var(a).total_cmp(&var(b))).unwrap_or(0);
            u[best] = 1.0;
            return u;
        }
        let far = |from: usize| *sample.iter().max_by(|&&p, &&q| self.dist2(x, from, p).total_cmp(&self.dist2(x, from, q))).unwrap_or(&from);
        let a = far(sample[0]);
        let b = far(a);
        for (j, v) in u.iter_mut().enumerate() {
            *v = self.z(x, a, j) - self.z(x, b, j);
        }
        if u.iter().all(|v| *v == 0.0) {
            u[0] = 1.0;
        }
        u
    }

    pub(crate) fn project(&self, row: &[f64], u: &[f64]) -> f64 {
        row.iter().zip(u).zip(self.scale).map(|((x, u), s)| x / s * u).sum()
    }

    pub(crate) fn order(&self, x: &[f64], offset: u64) -> Vec<usize> {
        let n = x.len() / self.d.max(1);
        let mut idx: Vec<usize> = (0..n).collect();
        self.split(x, &mut idx, offset);
        idx
    }

    fn split(&self, x: &[f64], idx: &mut [usize], off: u64) {
        let Some(cut) = cut_point(off, idx.len() as u64, self.per) else {
            return;
        };
        let cut = cut as usize;
        let u = self.direction(x, idx);
        let mut pairs: Vec<(f64, usize)> = idx.iter().map(|&i| (self.project(&x[i * self.d..(i + 1) * self.d], &u), i)).collect();
        pairs.select_nth_unstable_by(cut, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (slot, p) in idx.iter_mut().zip(&pairs) {
            *slot = p.1;
        }
        let (left, right) = idx.split_at_mut(cut);
        self.split(x, left, off);
        self.split(x, right, off + cut as u64);
    }
}

pub(crate) struct Top {
    pub dirs: Vec<Vec<f64>>,
    pub thr: Vec<f64>,
    pub depth: usize,
}

impl Top {
    pub(crate) fn fit(lay: &Layout<'_>, sample: &[f64], off: u64, n: u64, fan: usize) -> Self {
        let depth = fan.max(2).next_power_of_two().trailing_zeros() as usize;
        let nodes = (1usize << depth) - 1;
        let mut top = Self { dirs: vec![Vec::new(); nodes], thr: vec![f64::INFINITY; nodes], depth };
        let s = sample.len() / lay.d.max(1);
        let idx: Vec<usize> = (0..s).collect();
        top.fit_node(lay, sample, idx, 0, (off, n));
        top
    }

    fn fit_node(&mut self, lay: &Layout<'_>, x: &[f64], idx: Vec<usize>, node: usize, (off, n): (u64, u64)) {
        if node >= self.thr.len() || idx.len() < 2 {
            return;
        }
        let Some(cut) = cut_point(off, n, lay.per) else {
            return;
        };
        let u = lay.direction(x, &idx);
        let mut pairs: Vec<(f64, usize)> = idx.iter().map(|&i| (lay.project(&x[i * lay.d..(i + 1) * lay.d], &u), i)).collect();
        let k = ((cut as f64 / n as f64) * pairs.len() as f64).round().clamp(1.0, (pairs.len() - 1) as f64) as usize;
        pairs.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
        self.thr[node] = pairs[k].0;
        self.dirs[node] = u;
        let left: Vec<usize> = pairs[..k].iter().map(|p| p.1).collect();
        let right: Vec<usize> = pairs[k..].iter().map(|p| p.1).collect();
        self.fit_node(lay, x, left, 2 * node + 1, (off, cut));
        self.fit_node(lay, x, right, 2 * node + 2, (off + cut, n - cut));
    }

    pub(crate) fn route(&self, lay: &Layout<'_>, row: &[f64]) -> usize {
        let mut node = 0;
        for _ in 0..self.depth {
            let right = !self.dirs[node].is_empty() && lay.project(row, &self.dirs[node]) >= self.thr[node];
            node = 2 * node + 1 + usize::from(right);
        }
        node - self.thr.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_points_are_block_aligned_and_prefer_coarse_groups() {
        assert_eq!(cut_point(0, 64 * 10, 10), Some(320));
        assert_eq!(cut_point(0, 100 * 10, 10), Some(480));
        assert_eq!(cut_point(0, 10, 10), None);
        assert_eq!(cut_point(5, 20, 10), Some(5));
        let c = cut_point(0, 1000 * 10, 10).unwrap();
        assert_eq!(c % 2560, 0);
    }

    #[test]
    fn order_is_a_permutation_that_separates_clusters() {
        let mut x = Vec::new();
        for i in 0..64 {
            let c = if i % 4 < 2 { 0.0 } else { 100.0 };
            x.extend_from_slice(&[c + (i as f64) * 1e-3, c]);
        }
        for axis in [false, true] {
            let lay = Layout { d: 2, per: 8, scale: &[1.0, 1.0], axis };
            let ord = lay.order(&x, 0);
            let mut s = ord.clone();
            s.sort_unstable();
            assert_eq!(s, (0..64).collect::<Vec<_>>());
            let first: Vec<bool> = ord[..32].iter().map(|&i| i % 4 < 2).collect();
            assert!(first.iter().all(|&b| b == first[0]));
        }
    }

    #[test]
    fn top_routes_every_row_to_a_leaf() {
        let x: Vec<f64> = (0..400).map(|i| (i as f64 * 0.37).sin()).collect();
        let lay = Layout { d: 2, per: 4, scale: &[1.0, 1.0], axis: false };
        let top = Top::fit(&lay, &x, 0, 200, 8);
        let mut counts = [0usize; 8];
        for r in x.chunks_exact(2) {
            counts[top.route(&lay, r)] += 1;
        }
        assert_eq!(counts.iter().sum::<usize>(), 200);
        assert!(counts.iter().filter(|&&c| c > 0).count() >= 4);
    }
}
