pub(super) const LANES: usize = 16;
pub(super) const TILE_QUERIES: usize = 4;
const FIRST_CHECK_DIMS: usize = 8;
const CHECK_EVERY_DIMS: usize = 32;

pub(super) type TileDists = [[f32; LANES]; TILE_QUERIES];

pub(super) struct Tile<'a> {
    pub queries: &'a [f32],
    pub num_dim: usize,
    pub limits: &'a [f32],
}

impl Tile<'_> {
    #[inline]
    pub(super) fn dists(&self, panel: &[f32], fast: bool, out: &mut TileDists) -> bool {
        assert!(panel.len() == self.num_dim * LANES);
        assert!(self.queries.len() == self.limits.len() * self.num_dim && self.limits.len() <= TILE_QUERIES);
        #[cfg(target_arch = "x86_64")]
        if fast {
            return unsafe {
                match self.limits.len() {
                    1 => self.dists_avx2::<1>(panel, out),
                    2 => self.dists_avx2::<2>(panel, out),
                    3 => self.dists_avx2::<3>(panel, out),
                    _ => self.dists_avx2::<TILE_QUERIES>(panel, out),
                }
            };
        }
        let _ = fast;
        self.dists_portable(panel, out)
    }

    fn dists_portable(&self, panel: &[f32], out: &mut TileDists) -> bool {
        match self.limits.len() {
            1 => self.scan_portable::<1>(panel, out),
            2 => self.scan_portable::<2>(panel, out),
            3 => self.scan_portable::<3>(panel, out),
            _ => self.scan_portable::<TILE_QUERIES>(panel, out),
        }
    }

    fn scan_portable<const Q: usize>(&self, panel: &[f32], out: &mut TileDists) -> bool {
        let (columns, d) = (panel.as_chunks::<LANES>().0, self.num_dim);
        let mut acc = [[0.0f32; LANES]; Q];
        let (mut start, mut end) = (0, first_check(d));
        loop {
            for (i, sums) in acc.iter_mut().enumerate() {
                let query = &self.queries[i * d..(i + 1) * d];
                *sums = add_squares(*sums, &query[start..end], &columns[start..end]);
            }
            let near = acc.iter().zip(self.limits).any(|(sums, &limit)| any_within(sums, limit));
            if !near {
                return false;
            }
            if end == d {
                break;
            }
            (start, end) = (end, next_check(end, d));
        }
        out[..Q].copy_from_slice(&acc);
        true
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dists_avx2<const Q: usize>(&self, panel: &[f32], out: &mut TileDists) -> bool {
        use std::arch::x86_64::*;
        let (qs, xs, d) = (self.queries.as_ptr(), panel.as_ptr(), self.num_dim);
        let limits: [__m256; Q] = std::array::from_fn(|i| _mm256_set1_ps(self.limits[i]));
        let mut acc = [[_mm256_setzero_ps(); 2]; Q];
        let mut j = 0;
        let mut end = first_check(d);
        loop {
            while j < end {
                let x0 = _mm256_loadu_ps(xs.add(j * LANES));
                let x1 = _mm256_loadu_ps(xs.add(j * LANES + 8));
                for (i, a) in acc.iter_mut().enumerate() {
                    let q = _mm256_set1_ps(*qs.add(i * d + j));
                    let t0 = _mm256_sub_ps(q, x0);
                    a[0] = _mm256_fmadd_ps(t0, t0, a[0]);
                    let t1 = _mm256_sub_ps(q, x1);
                    a[1] = _mm256_fmadd_ps(t1, t1, a[1]);
                }
                j += 1;
            }
            let mut near = _mm256_setzero_ps();
            for (a, &limit) in acc.iter().zip(&limits) {
                let n0 = _mm256_cmp_ps::<_CMP_NGT_UQ>(a[0], limit);
                let n1 = _mm256_cmp_ps::<_CMP_NGT_UQ>(a[1], limit);
                near = _mm256_or_ps(near, _mm256_or_ps(n0, n1));
            }
            if _mm256_movemask_ps(near) == 0 {
                return false;
            }
            if end == d {
                break;
            }
            end = next_check(end, d);
        }
        for (o, a) in out.iter_mut().zip(&acc) {
            _mm256_storeu_ps(o.as_mut_ptr(), a[0]);
            _mm256_storeu_ps(o.as_mut_ptr().add(8), a[1]);
        }
        true
    }
}

#[inline(always)]
fn first_check(num_dim: usize) -> usize {
    FIRST_CHECK_DIMS.min(num_dim)
}

#[inline(always)]
fn next_check(checked_dims: usize, num_dim: usize) -> usize {
    (checked_dims + CHECK_EVERY_DIMS).min(num_dim)
}

#[inline(always)]
fn add_squares(mut sums: [f32; LANES], query: &[f32], columns: &[[f32; LANES]]) -> [f32; LANES] {
    for (&q, xs) in query.iter().zip(columns) {
        for (sum, &x) in sums.iter_mut().zip(xs) {
            *sum += (q - x) * (q - x);
        }
    }
    sums
}

#[inline(always)]
fn any_within(sums: &[f32; LANES], limit: f32) -> bool {
    sums.iter().fold(false, |any, &sum| any | within(sum, limit))
}

#[inline(always)]
pub(super) fn within(dist: f32, limit: f32) -> bool {
    dist <= limit || dist.is_nan() || limit.is_nan()
}

pub(super) fn has_fast_kernel() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_kernels_give_the_distances_unless_all_exceed_the_limits() {
        for d in [1, 7, 16, 17, 40] {
            for nq in 1..=TILE_QUERIES {
                let value = |i: usize| ((i * 7919 + 13) % 1009) as f32 / 1009.0;
                let queries: Vec<f32> = (0..nq * d).map(value).collect();
                let panel: Vec<f32> = (0..d * LANES).map(|i| value(i + 5000)).collect();
                let want = |q: usize, r: usize| -> f32 {
                    (0..d).map(|j| (queries[q * d + j] - panel[j * LANES + r]).powi(2)).sum()
                };
                for fast in [false, has_fast_kernel()] {
                    let mut out = [[0.0; LANES]; TILE_QUERIES];
                    let far = Tile { queries: &queries, num_dim: d, limits: &vec![-1.0; nq] };
                    assert!(!far.dists(&panel, fast, &mut out), "d={d} nq={nq} fast={fast}");
                    let mut limits = vec![-1.0; nq];
                    limits[nq - 1] = want(nq - 1, 15) * 1.001;
                    let near = Tile { queries: &queries, num_dim: d, limits: &limits };
                    assert!(near.dists(&panel, fast, &mut out), "d={d} nq={nq} fast={fast}");
                    for (q, row) in out.iter().enumerate().take(nq) {
                        for (r, &got) in row.iter().enumerate() {
                            assert!((got - want(q, r)).abs() <= 1e-5 * want(q, r), "d={d} q={q} r={r} fast={fast}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn both_kernels_stop_before_reading_coordinates_after_a_failed_check() {
        for d in [9, 41, 100] {
            let mut panel = vec![1.0; d * LANES];
            panel[FIRST_CHECK_DIMS * LANES..].fill(f32::NAN);
            for fast in [false, has_fast_kernel()] {
                let tile = Tile { queries: &vec![0.0; d], num_dim: d, limits: &[1.0] };
                assert!(!tile.dists(&panel, fast, &mut [[0.0; LANES]; TILE_QUERIES]), "D={d} fast={fast}");
            }
        }
    }

    #[test]
    fn undefined_distances_count_as_near() {
        for fast in [false, has_fast_kernel()] {
            let mut out = [[0.0; LANES]; TILE_QUERIES];
            let tile = Tile { queries: &[f32::INFINITY], num_dim: 1, limits: &[1.0] };
            assert!(tile.dists(&[f32::INFINITY; LANES], fast, &mut out), "fast={fast}");
        }
    }
}
