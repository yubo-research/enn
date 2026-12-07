#[derive(Clone, Debug)]
pub struct RowBatch {
    pub num_dim: usize,
    pub num_metrics: usize,
    pub ids: Vec<u32>,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
}

impl RowBatch {
    pub fn with_capacity(num_dim: usize, num_metrics: usize, cap: usize) -> Self {
        Self {
            num_dim,
            num_metrics,
            ids: Vec::with_capacity(cap),
            xs: Vec::with_capacity(cap * num_dim),
            ys: Vec::with_capacity(cap * num_metrics),
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn push(&mut self, id: u32, x: &[f64], y: &[f64]) {
        self.ids.push(id);
        self.xs.extend_from_slice(x);
        self.ys.extend_from_slice(y);
    }

    #[inline]
    pub fn x_row(&self, i: usize) -> &[f64] {
        let d = self.num_dim;
        &self.xs[i * d..(i + 1) * d]
    }

    #[inline]
    pub fn y_row(&self, i: usize) -> &[f64] {
        let m = self.num_metrics;
        &self.ys[i * m..(i + 1) * m]
    }

    pub fn clear(&mut self) {
        self.ids.clear();
        self.xs.clear();
        self.ys.clear();
    }

    pub fn reserve_rows(&mut self, rows: usize) {
        self.ids.reserve_exact(rows);
        self.xs.reserve_exact(rows * self.num_dim);
        self.ys.reserve_exact(rows * self.num_metrics);
    }

    fn shrink_if_sparse(&mut self) {
        if self.xs.capacity().saturating_sub(self.xs.len()) >= self.xs.capacity() / 8 {
            self.ids.shrink_to_fit();
            self.xs.shrink_to_fit();
            self.ys.shrink_to_fit();
        }
    }

    fn extract_matching(&mut self, keep_in_self: impl Fn(&[f64]) -> bool, out_count: usize) -> RowBatch {
        let (d, m) = (self.num_dim, self.num_metrics);
        let mut out = RowBatch::with_capacity(d, m, out_count);
        let mut w = 0;
        for i in 0..self.len() {
            if keep_in_self(self.x_row(i)) {
                if w != i {
                    self.ids[w] = self.ids[i];
                    self.xs.copy_within(i * d..(i + 1) * d, w * d);
                    self.ys.copy_within(i * m..(i + 1) * m, w * m);
                }
                w += 1;
            } else {
                out.push(self.ids[i], self.x_row(i), self.y_row(i));
            }
        }
        self.ids.truncate(w);
        self.xs.truncate(w * d);
        self.ys.truncate(w * m);
        self.shrink_if_sparse();
        out
    }

    pub fn split_off_where(&mut self, keep: impl Fn(&[f64]) -> bool) -> RowBatch {
        let (d, m) = (self.num_dim, self.num_metrics);
        let total = self.len();
        let kept = (0..total).filter(|&i| keep(self.x_row(i))).count();
        if kept == total {
            return RowBatch::with_capacity(d, m, 0);
        }
        if kept == 0 {
            return std::mem::replace(self, RowBatch::with_capacity(d, m, 0));
        }
        if kept >= total - kept {
            self.extract_matching(keep, total - kept)
        } else {
            let mut left = self.extract_matching(|x| !keep(x), kept);
            std::mem::swap(self, &mut left);
            left
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RowBatch;

    #[test]
    fn split_off_where_keeps_order_on_both_sides_and_frees_the_tail() {
        let mut rows = RowBatch::with_capacity(2, 1, 0);
        for id in 0..1000u32 {
            let x = f64::from(id);
            rows.push(id, &[x, -x], &[2.0 * x]);
        }
        let right = rows.split_off_where(|x| (x[0] as u32).is_multiple_of(3));
        assert_eq!(rows.len() + right.len(), 1000);
        assert!(rows.ids.iter().all(|&i| i.is_multiple_of(3)) && right.ids.iter().all(|&i| !i.is_multiple_of(3)));
        assert!(rows.ids.windows(2).all(|w| w[0] < w[1]) && right.ids.windows(2).all(|w| w[0] < w[1]));
        for b in [&rows, &right] {
            for i in 0..b.len() {
                let x = f64::from(b.ids[i]);
                assert_eq!((b.x_row(i), b.y_row(i)), (&[x, -x][..], &[2.0 * x][..]));
            }
        }
        assert_eq!(rows.xs.capacity(), rows.xs.len());
        assert_eq!(right.xs.capacity(), right.xs.len());
    }

    #[test]
    fn split_off_where_handles_all_none_and_minority_kept() {
        let make = |n: u32| {
            let mut b = RowBatch::with_capacity(2, 1, n as usize);
            for id in 0..n {
                let x = f64::from(id);
                b.push(id, &[x, -x], &[x * 3.0]);
            }
            b
        };
        let mut all = make(20);
        let right = all.split_off_where(|_| true);
        assert_eq!((all.len(), right.len()), (20, 0));

        let mut none = make(20);
        let right = none.split_off_where(|_| false);
        assert_eq!((none.len(), right.len()), (0, 20));
        assert_eq!(right.ids, (0..20u32).collect::<Vec<_>>());

        let mut minor = make(100);
        let right = minor.split_off_where(|x| x[0] < 10.0);
        assert_eq!(minor.ids, (0..10u32).collect::<Vec<_>>());
        assert_eq!(right.ids, (10..100u32).collect::<Vec<_>>());
    }
}
