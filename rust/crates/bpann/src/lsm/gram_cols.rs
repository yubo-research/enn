pub(crate) const COLS_MAX_DIM: usize = 16;


pub(crate) fn transpose(xs: &[f64], nr: usize, d: usize) -> Vec<f64> {
    let mut xt = vec![0.0f64; nr * d];
    for (r, row) in xs.chunks_exact(d).take(nr).enumerate() {
        for (j, &v) in row.iter().enumerate() {
            xt[j * nr + r] = v;
        }
    }
    xt
}

#[inline(always)]
fn tail(q: &[f64], xt: &[f64], nr: usize, r: usize) -> f64 {
    q.iter().enumerate().fold(0.0, |s, (j, &qv)| s + qv * xt[j * nr + r])
}

pub(crate) struct BoundScan<'a> {
    pub xt: &'a [f64],
    pub nx: &'a [f64],
    pub hx: &'a [f64],
    pub nr: usize,
    pub d: usize,
    pub eps: f64,
}

pub(crate) fn half_norms(nx: &[f64], eps: f64) -> Vec<f64> {
    nx.iter().map(|&n| 0.5 * n * (1.0 - eps)).collect()
}

fn lower_bound(scan: &BoundScan<'_>, q: &[f64], nq_i: f64, r: usize) -> f64 {
    let g = tail(q, scan.xt, scan.nr, r);
    let sum_n = nq_i + scan.nx[r];
    (sum_n - 2.0 * g) - scan.eps * sum_n
}

pub(crate) fn rows_within_cutoffs(
    scan: &BoundScan<'_>,
    rows: std::ops::Range<usize>,
    (qs, nq, cutoffs): (&[f64], &[f64], &[f64]),
    out: &mut [Vec<(u32, f64)>],
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe { rows_within_avx2(scan, rows, (qs, nq, cutoffs), out) };
        return;
    }
    for i in 0..nq.len() {
        rows_within_scalar(scan, &qs[i * scan.d..(i + 1) * scan.d], (nq[i], cutoffs[i]), rows.clone(), &mut out[i]);
    }
}

fn rows_within_scalar(scan: &BoundScan<'_>, q: &[f64], (nq_i, cut): (f64, f64), rows: std::ops::Range<usize>, out: &mut Vec<(u32, f64)>) {
    for r in rows {
        let lb = lower_bound(scan, q, nq_i, r);
        if lb <= cut {
            out.push((r as u32, lb));
        }
    }
}

const FQ: usize = 6;
const FR: usize = 8;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_within_avx2(
    scan: &BoundScan<'_>,
    rows: std::ops::Range<usize>,
    (qs, nq, cutoffs): (&[f64], &[f64], &[f64]),
    out: &mut [Vec<(u32, f64)>],
) {
    let d = scan.d;
    let qn = nq.len();
    let r_end = rows.end - rows.len() % FR;
    let mut i0 = 0;
    while i0 + FQ <= qn {
        let qb = &qs[i0 * d..(i0 + FQ) * d];
        let thr: [f64; FQ] = std::array::from_fn(|i| 0.5 * (nq[i0 + i] * (1.0 - scan.eps) - cutoffs[i0 + i]));
        let mut r0 = rows.start;
        while r0 < r_end {
            let masks = fused_tile(scan, qb, &thr, r0);
            if masks != 0 {
                push_tile_hits(scan, (qb, &nq[i0..i0 + FQ], &cutoffs[i0..i0 + FQ]), (r0, masks), &mut out[i0..i0 + FQ]);
            }
            r0 += FR;
        }
        for i in i0..i0 + FQ {
            rows_within_scalar(scan, &qs[i * d..(i + 1) * d], (nq[i], cutoffs[i]), r_end..rows.end, &mut out[i]);
        }
        i0 += FQ;
    }
    for i in i0..qn {
        rows_within_scalar(scan, &qs[i * d..(i + 1) * d], (nq[i], cutoffs[i]), rows.clone(), &mut out[i]);
    }
}

fn push_tile_hits(
    scan: &BoundScan<'_>,
    (qb, nq, cuts): (&[f64], &[f64], &[f64]),
    (r0, masks): (usize, u64),
    out: &mut [Vec<(u32, f64)>],
) {
    let d = scan.d;
    for (i, o) in out.iter_mut().enumerate() {
        let mut m = (masks >> (i * FR)) & 0xff;
        while m != 0 {
            let r = r0 + m.trailing_zeros() as usize;
            let lb = lower_bound(scan, &qb[i * d..(i + 1) * d], nq[i], r);
            if lb <= cuts[i] {
                o.push((r as u32, lb));
            }
            m &= m - 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fused_tile(scan: &BoundScan<'_>, qs: &[f64], thr: &[f64; FQ], r0: usize) -> u64 {
    use std::arch::x86_64::*;
    let (d, nr, xt) = (scan.d, scan.nr, scan.xt.as_ptr());
    let h0 = _mm256_sub_pd(_mm256_setzero_pd(), _mm256_loadu_pd(scan.hx.as_ptr().add(r0)));
    let h1 = _mm256_sub_pd(_mm256_setzero_pd(), _mm256_loadu_pd(scan.hx.as_ptr().add(r0 + 4)));
    let mut acc = [[h0, h1]; FQ];
    for j in 0..d {
        let x0 = _mm256_loadu_pd(xt.add(j * nr + r0));
        let x1 = _mm256_loadu_pd(xt.add(j * nr + r0 + 4));
        for (i, a) in acc.iter_mut().enumerate() {
            let q = _mm256_set1_pd(*qs.get_unchecked(i * d + j));
            a[0] = _mm256_fmadd_pd(q, x0, a[0]);
            a[1] = _mm256_fmadd_pd(q, x1, a[1]);
        }
    }
    let mut masks = 0u64;
    for (i, a) in acc.iter().enumerate() {
        let t = _mm256_set1_pd(thr[i]);
        let m0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(a[0], t)) as u64;
        let m1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(a[1], t)) as u64;
        masks |= (m0 | (m1 << 4)) << (i * FR);
    }
    masks
}

pub(crate) struct Narrow {
    pub stride: usize,
    pub xt: Vec<f32>,
    pub hx: Vec<f32>,
    pub eps: f64,
}

pub(crate) fn narrow_scan(xt: &[f64], nx: &[f64], d: usize) -> Option<Narrow> {
    let eps = 4.0 * (d + 4) as f64 * f32::EPSILON as f64;
    if nx.is_empty() || !nx.iter().all(|&n| fits_narrow(n)) {
        return None;
    }
    let nr = nx.len();
    let stride = nr.div_ceil(NR32) * NR32;
    let mut xt32 = vec![0.0f32; d * stride];
    for (dst, src) in xt32.chunks_exact_mut(stride).zip(xt.chunks_exact(nr)) {
        for (o, &v) in dst.iter_mut().zip(src) {
            *o = v as f32;
        }
    }
    let mut hx = vec![f32::NAN; stride];
    for (h, &n) in hx.iter_mut().zip(nx) {
        *h = f32_at_most(0.5 * n * (1.0 - eps));
    }
    Some(Narrow { stride, xt: xt32, hx, eps })
}

const NR32: usize = 16;

fn f32_at_most(v: f64) -> f32 {
    let r = v as f32;
    if v.is_nan() || r as f64 <= v {
        return r;
    }
    if r == 0.0 {
        return -f32::from_bits(1);
    }
    let bits = r.to_bits();
    f32::from_bits(if r > 0.0 { bits - 1 } else { bits + 1 })
}

fn fits_narrow(norm: f64) -> bool {
    norm.is_finite() && norm < f32::MAX as f64 / 64.0
}

pub(crate) fn rows_within_narrow(
    scan: &BoundScan<'_>,
    narrow: &Narrow,
    rows: std::ops::Range<usize>,
    (qs, nq, cutoffs): (&[f64], &[f64], &[f64]),
    out: &mut [Vec<(u32, f64)>],
) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe { rows_within_narrow_avx2(scan, narrow, rows, (qs, nq, cutoffs), out) };
        return;
    }
    let _ = narrow;
    rows_within_cutoffs(scan, rows, (qs, nq, cutoffs), out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_within_narrow_avx2(
    scan: &BoundScan<'_>,
    narrow: &Narrow,
    rows: std::ops::Range<usize>,
    (qs, nq, cutoffs): (&[f64], &[f64], &[f64]),
    out: &mut [Vec<(u32, f64)>],
) {
    let d = scan.d;
    let qn = nq.len();
    let (t_start, t_end) = (rows.start - rows.start % NR32, rows.end.div_ceil(NR32) * NR32);
    let mut q32 = [0.0f32; FQ * COLS_MAX_DIM];
    let mut i0 = 0;
    while i0 + FQ <= qn {
        let qb = &qs[i0 * d..(i0 + FQ) * d];
        if !nq[i0..i0 + FQ].iter().all(|&n| fits_narrow(n)) {
            for i in i0..i0 + FQ {
                rows_within_scalar(scan, &qs[i * d..(i + 1) * d], (nq[i], cutoffs[i]), rows.clone(), &mut out[i]);
            }
            i0 += FQ;
            continue;
        }
        for (dst, &v) in q32.iter_mut().zip(qb) {
            *dst = v as f32;
        }
        let thr: [f32; FQ] = std::array::from_fn(|i| f32_at_most(0.5 * (nq[i0 + i] * (1.0 - narrow.eps) - cutoffs[i0 + i])));
        let mut r0 = t_start;
        while r0 < t_end {
            let masks = narrow_tile(scan.d, narrow, &q32[..FQ * d], &thr, r0);
            for (i, &m) in masks.iter().enumerate() {
                if m != 0 {
                    push_hits(scan, (&qb[i * d..(i + 1) * d], nq[i0 + i], cutoffs[i0 + i]), (r0, m, &rows), &mut out[i0 + i]);
                }
            }
            r0 += NR32;
        }
        i0 += FQ;
    }
    for i in i0..qn {
        rows_within_scalar(scan, &qs[i * d..(i + 1) * d], (nq[i], cutoffs[i]), rows.clone(), &mut out[i]);
    }
}

fn push_hits(scan: &BoundScan<'_>, (q, nq_i, cut): (&[f64], f64, f64), (r0, mut m, rows): (usize, u32, &std::ops::Range<usize>), out: &mut Vec<(u32, f64)>) {
    while m != 0 {
        let r = r0 + m.trailing_zeros() as usize;
        if !rows.contains(&r) {
            m &= m - 1;
            continue;
        }
        let lb = lower_bound(scan, q, nq_i, r);
        if lb <= cut {
            out.push((r as u32, lb));
        }
        m &= m - 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn narrow_tile(d: usize, narrow: &Narrow, q32: &[f32], thr: &[f32; FQ], r0: usize) -> [u32; FQ] {
    use std::arch::x86_64::*;
    let (nr, xt) = (narrow.stride, narrow.xt.as_ptr());
    let zero = _mm256_setzero_ps();
    let h0 = _mm256_sub_ps(zero, _mm256_loadu_ps(narrow.hx.as_ptr().add(r0)));
    let h1 = _mm256_sub_ps(zero, _mm256_loadu_ps(narrow.hx.as_ptr().add(r0 + 8)));
    let mut acc = [[h0, h1]; FQ];
    for j in 0..d {
        let x0 = _mm256_loadu_ps(xt.add(j * nr + r0));
        let x1 = _mm256_loadu_ps(xt.add(j * nr + r0 + 8));
        for (i, a) in acc.iter_mut().enumerate() {
            let q = _mm256_set1_ps(*q32.get_unchecked(i * d + j));
            a[0] = _mm256_fmadd_ps(q, x0, a[0]);
            a[1] = _mm256_fmadd_ps(q, x1, a[1]);
        }
    }
    let mut masks = [0u32; FQ];
    for (i, a) in acc.iter().enumerate() {
        let t = _mm256_set1_ps(thr[i]);
        let m0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(a[0], t)) as u32;
        let m1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(a[1], t)) as u32;
        masks[i] = m0 | (m1 << 8);
    }
    masks
}

pub(crate) fn upper_bounds(scan: &BoundScan<'_>, qs: &[f64], nq: &[f64], out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe { upper_bounds_avx2(scan, qs, nq, out) };
        return;
    }
    upper_bounds_rows(scan, qs, nq, 0..scan.nr, out);
}

fn upper_bounds_rows(scan: &BoundScan<'_>, qs: &[f64], nq: &[f64], rows: std::ops::Range<usize>, out: &mut [f64]) {
    let (d, nr) = (scan.d, scan.nr);
    for (i, &nq_i) in nq.iter().enumerate() {
        let q = &qs[i * d..(i + 1) * d];
        for r in rows.clone() {
            let sum_n = nq_i + scan.nx[r];
            out[i * nr + r] = (sum_n - 2.0 * tail(q, scan.xt, nr, r)) + scan.eps * sum_n;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn upper_bounds_avx2(scan: &BoundScan<'_>, qs: &[f64], nq: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;
    let (d, nr, xt) = (scan.d, scan.nr, scan.xt.as_ptr());
    let r_end = nr - nr % FR;
    let (two, up) = (_mm256_set1_pd(2.0), _mm256_set1_pd(1.0 + scan.eps));
    let mut i0 = 0;
    while i0 + FQ <= nq.len() {
        let mut r0 = 0;
        while r0 < r_end {
            let mut acc = [[_mm256_setzero_pd(); 2]; FQ];
            for j in 0..d {
                let x0 = _mm256_loadu_pd(xt.add(j * nr + r0));
                let x1 = _mm256_loadu_pd(xt.add(j * nr + r0 + 4));
                for (i, a) in acc.iter_mut().enumerate() {
                    let q = _mm256_set1_pd(*qs.get_unchecked((i0 + i) * d + j));
                    a[0] = _mm256_fmadd_pd(q, x0, a[0]);
                    a[1] = _mm256_fmadd_pd(q, x1, a[1]);
                }
            }
            for (i, a) in acc.iter().enumerate() {
                let vq = _mm256_set1_pd(nq[i0 + i]);
                for (h, g) in a.iter().enumerate() {
                    let sum_n = _mm256_add_pd(vq, _mm256_loadu_pd(scan.nx.as_ptr().add(r0 + h * 4)));
                    let ub = _mm256_sub_pd(_mm256_mul_pd(up, sum_n), _mm256_mul_pd(two, *g));
                    _mm256_storeu_pd(out.as_mut_ptr().add((i0 + i) * nr + r0 + h * 4), ub);
                }
            }
            r0 += FR;
        }
        i0 += FQ;
    }
    let tail_q = i0;
    upper_bounds_rows(scan, &qs[..tail_q * d], &nq[..tail_q], r_end..nr, out);
    let rest = &mut out[tail_q * nr..];
    upper_bounds_rows(scan, &qs[tail_q * d..], &nq[tail_q..], 0..nr, rest);
}

#[cfg(test)]
mod tests {
    use super::transpose;

    #[test]
    fn upper_bounds_are_never_below_the_squared_distance() {
        use super::{upper_bounds, BoundScan};
        let mut st = 5u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for &(qn, nr, d) in &[(1, 1, 1), (3, 15, 2), (6, 16, 10), (9, 37, 10), (13, 70, 16)] {
            let qs: Vec<f64> = (0..qn * d).map(|_| next()).collect();
            let xs: Vec<f64> = (0..nr * d).map(|_| next()).collect();
            let sq = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>();
            let nq: Vec<f64> = qs.chunks(d).map(sq).collect();
            let nx: Vec<f64> = xs.chunks(d).map(sq).collect();
            let xt = transpose(&xs, nr, d);
            let eps = 16.0 * (d + 4) as f64 * f64::EPSILON;
            let scan = BoundScan { xt: &xt, nx: &nx, hx: &[], nr, d, eps };
            let mut out = vec![f64::NAN; qn * nr];
            upper_bounds(&scan, &qs, &nq, &mut out);
            for i in 0..qn {
                for r in 0..nr {
                    let dist: f64 = (0..d).map(|j| (qs[i * d + j] - xs[r * d + j]).powi(2)).sum();
                    let ub = out[i * nr + r];
                    assert!(ub >= dist && ub <= dist + 1e-9, "({qn},{nr},{d}) q{i} r{r}");
                }
            }
        }
    }

    #[test]
    fn rows_within_cutoffs_keeps_every_row_within_the_cutoff_in_row_order() {
        use super::{narrow_scan, rows_within_cutoffs, rows_within_narrow, BoundScan};
        let mut st = 9u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        for &(qn, nr, d) in &[(1, 1, 3), (5, 7, 10), (6, 8, 10), (13, 61, 16), (20, 100, 8), (12, 300, 10)] {
            let qs: Vec<f64> = (0..qn * d).map(|_| next()).collect();
            let xs: Vec<f64> = (0..nr * d).map(|_| next()).collect();
            let sq = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>();
            let nq: Vec<f64> = qs.chunks(d).map(sq).collect();
            let nx: Vec<f64> = xs.chunks(d).map(sq).collect();
            let dist = |i: usize, r: usize| (0..d).map(|j| (qs[i * d + j] - xs[r * d + j]).powi(2)).sum::<f64>();
            let cutoffs: Vec<f64> = (0..qn).map(|i| dist(i, i % nr) + 0.05).collect();
            let xt = transpose(&xs, nr, d);
            let eps = 16.0 * (d + 4) as f64 * f64::EPSILON;
            let hx = super::half_norms(&nx, eps);
            let scan = BoundScan { xt: &xt, nx: &nx, hx: &hx, nr, d, eps };
            let narrow = narrow_scan(&xt, &nx, d);
            assert!(narrow.is_some(), "({qn},{nr},{d}) narrow eligibility");
            for start in [0, nr / 3] {
                let mut wide = vec![Vec::new(); qn];
                rows_within_cutoffs(&scan, start..nr, (&qs, &nq, &cutoffs), &mut wide);
                let mut outs = vec![wide];
                if let Some(nw) = narrow.as_ref() {
                    let mut out = vec![Vec::new(); qn];
                    rows_within_narrow(&scan, nw, start..nr, (&qs, &nq, &cutoffs), &mut out);
                    outs.push(out);
                }
                for out in &outs {
                    for i in 0..qn {
                        let rows: Vec<usize> = out[i].iter().map(|&(r, _)| r as usize).collect();
                        assert!(rows.windows(2).all(|w| w[0] < w[1]), "({qn},{nr},{d}) q{i} not in row order");
                        for &(r, lb) in &out[i] {
                            assert!(r as usize >= start && lb <= cutoffs[i] && lb <= dist(i, r as usize) + 1e-12);
                        }
                        for r in start..nr {
                            if dist(i, r) <= cutoffs[i] {
                                assert!(rows.contains(&r), "({qn},{nr},{d}) q{i} r{r} missing");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn f32_at_most_never_rounds_up() {
        for v in [0.0, 1.0, -1.0, 0.1, -0.1, 1e-40, -1e-40, 3.000_000_1, -3.000_000_1, 1e30, f64::NEG_INFINITY, f64::INFINITY] {
            let r = super::f32_at_most(v);
            assert!(r as f64 <= v, "{v} -> {r}");
            assert!(v.is_infinite() || (v - r as f64).abs() <= v.abs() * 2.5e-7 + 3e-45, "{v} -> {r}");
        }
    }

    #[test]
    fn narrow_scan_is_refused_only_for_norms_out_of_single_precision_range() {
        let (nr, d) = (64, 10);
        let xs: Vec<f64> = (0..nr * d).map(|i| (i % 7) as f64 * 1e-3).collect();
        let mut nx: Vec<f64> = xs.chunks(d).map(|v| v.iter().map(|a| a * a).sum()).collect();
        let xt = transpose(&xs, nr, d);
        assert!(super::narrow_scan(&xt, &nx, d).is_some());
        let nw = super::narrow_scan(&xt, &nx, d).unwrap();
        let mut qs = vec![0.0f64; 6 * d];
        qs[0] = 1e30;
        let nq: Vec<f64> = qs.chunks(d).map(|v| v.iter().map(|a| a * a).sum()).collect();
        let eps = 16.0 * (d + 4) as f64 * f64::EPSILON;
        let hx = super::half_norms(&nx, eps);
        let scan = super::BoundScan { xt: &xt, nx: &nx, hx: &hx, nr, d, eps };
        let mut out = vec![Vec::new(); 6];
        super::rows_within_narrow(&scan, &nw, 0..nr, (&qs, &nq, &[f64::INFINITY; 6]), &mut out);
        assert!(out.iter().all(|o| o.len() == nr), "huge query must fall back to the f64 scan");
        nx[3] = 1e300;
        assert!(super::narrow_scan(&xt, &nx, d).is_none());
        assert!(super::narrow_scan(&[], &[], d).is_none());
    }
}
