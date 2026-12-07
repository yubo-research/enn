use std::borrow::Cow;

use ndarray::ArrayView1;

pub const SAME_POINT_D2: f64 = 1e-15;
pub const HEAVY_DIMS: usize = 8;
const PREFIX_REJECT_SLACK: f64 = 1.0 + 1e-9;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct HeavyDims(Vec<usize>);

impl HeavyDims {
    pub fn new(inv_scale: &[f64]) -> Self {
        if inv_scale.len() < 2 * HEAVY_DIMS
            || inv_scale.iter().all(|&v| v == inv_scale[0])
        {
            return Self(Vec::new());
        }
        let mut order: Vec<usize> = (0..inv_scale.len()).collect();
        order.sort_by(|&a, &b| inv_scale[b].total_cmp(&inv_scale[a]).then(a.cmp(&b)));
        order.truncate(HEAVY_DIMS);
        Self(order)
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    #[inline]
    pub fn exceeds(&self, limit: f64, mut term: impl FnMut(usize) -> f64) -> bool {
        if self.0.is_empty() || !limit.is_finite() {
            return false;
        }
        let partial: f64 = self.0.iter().map(|&j| term(j)).sum();
        partial > limit * PREFIX_REJECT_SLACK
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScaledMetric {
    scale: Option<Vec<f64>>,
    inv_scale: Vec<f64>,
    heavy: HeavyDims,
}

impl ScaledMetric {
    pub fn unscaled(num_dim: usize) -> Self {
        let inv_scale = vec![1.0; num_dim];
        Self {
            scale: None,
            heavy: HeavyDims::new(&inv_scale),
            inv_scale,
        }
    }

    pub fn scaled(x_scale: &[f64]) -> Self {
        let inv_scale: Vec<f64> = x_scale.iter().map(|&s| 1.0 / s).collect();
        Self {
            scale: Some(x_scale.to_vec()),
            heavy: HeavyDims::new(&inv_scale),
            inv_scale,
        }
    }

    pub fn heavy_dims(&self) -> &HeavyDims {
        &self.heavy
    }

    #[inline]
    pub fn sq_dist_within(&self, a: &[f64], b: &[f64], limit: f64) -> Option<f64> {
        let term = |j: usize| {
            let delta = if self.scale.is_some() {
                (a[j] - b[j]) * self.inv_scale[j]
            } else {
                a[j] - b[j]
            };
            delta * delta
        };
        if self.heavy.exceeds(limit, term) {
            return None;
        }
        Some(self.sq_dist(a, b)).filter(|&d| d <= limit)
    }

    pub fn scale(&self) -> Option<&[f64]> {
        self.scale.as_deref()
    }

    pub fn inv_scale(&self) -> &[f64] {
        &self.inv_scale
    }

    #[inline]
    pub fn sq_dist(&self, a: &[f64], b: &[f64]) -> f64 {
        if self.scale.is_some() {
            scaled_sq_l2_inv(a, b, &self.inv_scale)
        } else {
            unscaled_sq_l2(a, b)
        }
    }

    #[inline]
    pub fn is_same_point(&self, a: &[f64], b: &[f64]) -> bool {
        self.sq_dist(a, b) <= SAME_POINT_D2
    }
}

#[inline(always)]
fn unscaled_sq_l2_scalar(a: &[f64], b: &[f64]) -> f64 {
    const LANES: usize = 4;
    let mut acc = [0.0f64; LANES];
    let (ac, bc) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (ax, bx) in ac.zip(bc) {
        for l in 0..LANES {
            let d = ax[l] - bx[l];
            acc[l] += d * d;
        }
    }
    let mut dist = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&ai, &bi) in ar.iter().zip(br.iter()) {
        let d = ai - bi;
        dist += d * d;
    }
    dist.max(0.0)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn unscaled_sq_l2_avx2(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = a.len().min(b.len());
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 8 <= d {
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(ap.add(j)), _mm256_loadu_pd(bp.add(j)));
        let d1 = _mm256_sub_pd(_mm256_loadu_pd(ap.add(j + 4)), _mm256_loadu_pd(bp.add(j + 4)));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
        j += 8;
    }
    if j + 4 <= d {
        let d0 = _mm256_sub_pd(_mm256_loadu_pd(ap.add(j)), _mm256_loadu_pd(bp.add(j)));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(acc0, acc1));
    let mut dist = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while j < d {
        let diff = *ap.add(j) - *bp.add(j);
        dist += diff * diff;
        j += 1;
    }
    dist.max(0.0)
}

#[inline]
fn unscaled_sq_l2(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if a.len() >= 16 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return unsafe { unscaled_sq_l2_avx2(a, b) };
    }
    unscaled_sq_l2_scalar(a, b)
}

#[inline(always)]
fn scaled_sq_l2_inv_scalar(a: &[f64], b: &[f64], inv_scale: &[f64]) -> f64 {
    const LANES: usize = 4;
    let mut acc = [0.0f64; LANES];
    let (ac, bc, ic) = (
        a.chunks_exact(LANES),
        b.chunks_exact(LANES),
        inv_scale.chunks_exact(LANES),
    );
    let (ar, br, ir) = (ac.remainder(), bc.remainder(), ic.remainder());
    for ((ax, bx), ix) in ac.zip(bc).zip(ic) {
        for l in 0..LANES {
            let d = (ax[l] - bx[l]) * ix[l];
            acc[l] += d * d;
        }
    }
    let mut dist = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for ((&ai, &bi), &inv) in ar.iter().zip(br.iter()).zip(ir.iter()) {
        let d = (ai - bi) * inv;
        dist += d * d;
    }
    dist.max(0.0)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn scaled_sq_l2_inv_avx2(a: &[f64], b: &[f64], inv_scale: &[f64]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = a.len().min(b.len()).min(inv_scale.len());
    let (ap, bp, ip) = (a.as_ptr(), b.as_ptr(), inv_scale.as_ptr());
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut j = 0usize;
    while j + 8 <= d {
        let d0 = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(ap.add(j)), _mm256_loadu_pd(bp.add(j))), _mm256_loadu_pd(ip.add(j)));
        let d1 = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(ap.add(j + 4)), _mm256_loadu_pd(bp.add(j + 4))), _mm256_loadu_pd(ip.add(j + 4)));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
        j += 8;
    }
    if j + 4 <= d {
        let d0 = _mm256_mul_pd(_mm256_sub_pd(_mm256_loadu_pd(ap.add(j)), _mm256_loadu_pd(bp.add(j))), _mm256_loadu_pd(ip.add(j)));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(acc0, acc1));
    let mut dist = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while j < d {
        let diff = (*ap.add(j) - *bp.add(j)) * *ip.add(j);
        dist += diff * diff;
        j += 1;
    }
    dist.max(0.0)
}

#[inline]
fn scaled_sq_l2_inv(a: &[f64], b: &[f64], inv_scale: &[f64]) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if a.len() >= 16 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return unsafe { scaled_sq_l2_inv_avx2(a, b, inv_scale) };
    }
    scaled_sq_l2_inv_scalar(a, b, inv_scale)
}

#[inline(always)]
fn box_sq_dist_scalar(query: &[f64], lo: &[f64], hi: &[f64], inv_scale: &[f64]) -> f64 {
    const LANES: usize = 4;
    let mut acc = [0.0f64; LANES];
    let (qc, loc, hic, ic) = (
        query.chunks_exact(LANES),
        lo.chunks_exact(LANES),
        hi.chunks_exact(LANES),
        inv_scale.chunks_exact(LANES),
    );
    let (qr, lor, hir, ir) = (qc.remainder(), loc.remainder(), hic.remainder(), ic.remainder());
    for (((qb, lob), hib), ib) in qc.zip(loc).zip(hic).zip(ic) {
        for l in 0..LANES {
            let gap = (lob[l] - qb[l]).max(qb[l] - hib[l]).max(0.0);
            let sgap = gap * ib[l];
            acc[l] += sgap * sgap;
        }
    }
    let mut lb = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (((&q, &l), &h), &inv) in qr.iter().zip(lor).zip(hir).zip(ir) {
        let gap = (l - q).max(q - h).max(0.0);
        let sgap = gap * inv;
        lb += sgap * sgap;
    }
    lb
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn box_sq_dist_avx2(query: &[f64], lo: &[f64], hi: &[f64], inv_scale: &[f64]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = query.len();
    let (qp, lp, hp, ip) = (query.as_ptr(), lo.as_ptr(), hi.as_ptr(), inv_scale.as_ptr());
    let zero = _mm256_setzero_pd();
    let mut acc0 = zero;
    let mut acc1 = zero;
    let mut j = 0usize;
    while j + 8 <= d {
        let q0 = _mm256_loadu_pd(qp.add(j));
        let q1 = _mm256_loadu_pd(qp.add(j + 4));
        let g0 = _mm256_max_pd(
            _mm256_max_pd(_mm256_sub_pd(_mm256_loadu_pd(lp.add(j)), q0), _mm256_sub_pd(q0, _mm256_loadu_pd(hp.add(j)))),
            zero,
        );
        let g1 = _mm256_max_pd(
            _mm256_max_pd(_mm256_sub_pd(_mm256_loadu_pd(lp.add(j + 4)), q1), _mm256_sub_pd(q1, _mm256_loadu_pd(hp.add(j + 4)))),
            zero,
        );
        let s0 = _mm256_mul_pd(g0, _mm256_loadu_pd(ip.add(j)));
        let s1 = _mm256_mul_pd(g1, _mm256_loadu_pd(ip.add(j + 4)));
        acc0 = _mm256_fmadd_pd(s0, s0, acc0);
        acc1 = _mm256_fmadd_pd(s1, s1, acc1);
        j += 8;
    }
    if j + 4 <= d {
        let q0 = _mm256_loadu_pd(qp.add(j));
        let g0 = _mm256_max_pd(
            _mm256_max_pd(_mm256_sub_pd(_mm256_loadu_pd(lp.add(j)), q0), _mm256_sub_pd(q0, _mm256_loadu_pd(hp.add(j)))),
            zero,
        );
        let s0 = _mm256_mul_pd(g0, _mm256_loadu_pd(ip.add(j)));
        acc0 = _mm256_fmadd_pd(s0, s0, acc0);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(acc0, acc1));
    let mut lb = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while j < d {
        let q = *qp.add(j);
        let gap = (*lp.add(j) - q).max(q - *hp.add(j)).max(0.0);
        let sgap = gap * *ip.add(j);
        lb += sgap * sgap;
        j += 1;
    }
    lb
}

#[inline]
pub fn box_sq_dist(query: &[f64], lo: &[f64], hi: &[f64], inv_scale: &[f64]) -> f64 {
    if lo.len() != query.len() || hi.len() != query.len() || inv_scale.len() != query.len() {
        return 0.0;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if query.len() >= 16 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return unsafe { box_sq_dist_avx2(query, lo, hi, inv_scale) };
    }
    box_sq_dist_scalar(query, lo, hi, inv_scale)
}

#[inline]
fn scaled_sq_l2(a: &[f64], b: &[f64], scale: Option<&[f64]>) -> f64 {
    let mut dist = 0.0f64;
    if let Some(scale) = scale {
        for ((&ai, &bi), &s) in a.iter().zip(b.iter()).zip(scale.iter()) {
            let delta = ai / s - bi / s;
            dist += delta * delta;
        }
    } else {
        return unscaled_sq_l2(a, b);
    }
    dist.max(0.0)
}

pub fn row_sq_l2(
    x: ArrayView1<f64>,
    y: ArrayView1<f64>,
    scale_x: bool,
    x_scale: ArrayView1<f64>,
) -> f64 {
    let a = contiguous(&x);
    let b = contiguous(&y);
    let scale = scale_x.then(|| contiguous(&x_scale));
    scaled_sq_l2(&a, &b, scale.as_deref())
}

fn contiguous<'a>(v: &'a ArrayView1<'_, f64>) -> Cow<'a, [f64]> {
    v.as_slice().map_or_else(|| Cow::Owned(v.to_vec()), Cow::Borrowed)
}

#[cfg(test)]
mod kiss_coverage_tests {
    use ndarray::array;

    #[test]
    fn row_sq_l2_divides_by_the_scale_only_when_scaling_is_on() {
        let a = array![0.0, 0.0];
        let b = array![2.0, 0.0];
        let s = array![2.0, 1.0];
        assert_eq!(super::row_sq_l2(a.view(), b.view(), false, s.view()), 4.0);
        assert_eq!(super::row_sq_l2(a.view(), b.view(), true, s.view()), 1.0);
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn heavy_dims_need_twice_their_count_and_pick_the_largest_weights() {
        assert!(super::HeavyDims::new(&[1.0; 2 * super::HEAVY_DIMS - 1]).dims().is_empty());
        let mut inv = vec![0.01; 40];
        for (rank, j) in [7usize, 3, 31, 12, 0, 25, 19, 38].into_iter().enumerate() {
            inv[j] = 100.0 - rank as f64;
        }
        assert_eq!(super::HeavyDims::new(&inv).dims(), &[7, 3, 31, 12, 0, 25, 19, 38]);
    }

    #[test]
    fn heavy_dims_is_empty_when_all_weights_are_equal() {
        assert!(super::HeavyDims::new(&[1.0; 100]).dims().is_empty());
        assert!(super::HeavyDims::new(&[3.5; 40]).dims().is_empty());
    }

    #[test]
    fn sq_dist_within_agrees_with_the_full_distance_at_every_limit() {
        let mut st = 42u64;
        let d = 100;
        let scale: Vec<f64> = (0..d).map(|j| if j % 17 == 0 { 0.05 } else { 30.0 }).collect();
        for metric in [super::ScaledMetric::scaled(&scale), super::ScaledMetric::unscaled(d)] {
            for _ in 0..500 {
                let a: Vec<f64> = (0..d).map(|_| lcg(&mut st)).collect();
                let b: Vec<f64> = (0..d).map(|_| lcg(&mut st)).collect();
                let full = metric.sq_dist(&a, &b);
                for limit in [full * 0.5, full * (1.0 - 1e-12), full, full * 2.0, f64::INFINITY] {
                    let want = (full <= limit).then_some(full);
                    assert_eq!(metric.sq_dist_within(&a, &b, limit), want, "limit {limit} full {full}");
                }
            }
        }
    }

    #[test]
    fn avx2_distances_and_box_dist_match_scalar_across_tail_lengths_and_nan() {
        let mut st = 9876u64;
        for d in [1usize, 3, 4, 7, 8, 15, 16, 17, 31, 32, 100, 103] {
            let a: Vec<f64> = (0..d).map(|_| lcg(&mut st) * 4.0 - 2.0).collect();
            let b: Vec<f64> = (0..d).map(|_| lcg(&mut st) * 4.0 - 2.0).collect();
            let lo: Vec<f64> = (0..d).map(|_| lcg(&mut st) * 2.0 - 2.0).collect();
            let hi: Vec<f64> = lo.iter().map(|&v| v + lcg(&mut st) * 2.0).collect();
            let inv: Vec<f64> = (0..d).map(|_| 0.1 + lcg(&mut st) * 10.0).collect();
            let du = super::unscaled_sq_l2(&a, &b);
            let du_s = super::unscaled_sq_l2_scalar(&a, &b);
            assert!((du - du_s).abs() <= 1e-11 * du_s.max(1.0), "d={d} du={du} du_s={du_s}");
            let ds = super::scaled_sq_l2_inv(&a, &b, &inv);
            let ds_s = super::scaled_sq_l2_inv_scalar(&a, &b, &inv);
            assert!((ds - ds_s).abs() <= 1e-11 * ds_s.max(1.0), "d={d} ds={ds} ds_s={ds_s}");
            let db = super::box_sq_dist(&a, &lo, &hi, &inv);
            let db_s = super::box_sq_dist_scalar(&a, &lo, &hi, &inv);
            assert!((db - db_s).abs() <= 1e-11 * db_s.max(1.0), "d={d} db={db} db_s={db_s}");
        }
        let mut q_nan = vec![0.5; 20];
        q_nan[7] = f64::NAN;
        assert_eq!(super::box_sq_dist(&q_nan, &[0.0; 20], &[1.0; 20], &[2.0; 20]), 0.0);
    }
}
