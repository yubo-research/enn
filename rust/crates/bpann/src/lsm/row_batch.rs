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

    pub fn split_off_where(&mut self, keep: impl Fn(&[f64]) -> bool) -> RowBatch {
        let (d, m) = (self.num_dim, self.num_metrics);
        let kept = (0..self.len()).filter(|&i| keep(self.x_row(i))).count();
        let mut out = RowBatch::with_capacity(d, m, self.len() - kept);
        let mut w = 0;
        for i in 0..self.len() {
            if keep(self.x_row(i)) {
                self.ids[w] = self.ids[i];
                self.xs.copy_within(i * d..(i + 1) * d, w * d);
                self.ys.copy_within(i * m..(i + 1) * m, w * m);
                w += 1;
            } else {
                out.push(self.ids[i], self.x_row(i), self.y_row(i));
            }
        }
        self.ids.truncate(w);
        self.xs.truncate(w * d);
        self.ys.truncate(w * m);
        self.ids.shrink_to_fit();
        self.xs.shrink_to_fit();
        self.ys.shrink_to_fit();
        out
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
}
