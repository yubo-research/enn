#[inline(always)]
fn dot_pair(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let (ac, bc) = (a.chunks_exact(4), b.chunks_exact(4));
    for (ax, bx) in ac.clone().zip(bc.clone()) {
        for l in 0..4 {
            acc[l] += ax[l] * bx[l];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        s += x * y;
    }
    s
}

#[inline(always)]
fn dot_4x2(q: [&[f64]; 4], x: [&[f64]; 2]) -> [[f64; 2]; 4] {
    let mut acc = [[[0.0f64; 4]; 2]; 4];
    let n4 = q[0].len() / 4;
    for blk in 0..n4 {
        let off = blk * 4;
        for l in 0..4 {
            let x0 = x[0][off + l];
            let x1 = x[1][off + l];
            for i in 0..4 {
                let qv = q[i][off + l];
                acc[i][0][l] += qv * x0;
                acc[i][1][l] += qv * x1;
            }
        }
    }
    let mut out = [[0.0f64; 2]; 4];
    for i in 0..4 {
        for j in 0..2 {
            let a = acc[i][j];
            out[i][j] = (a[0] + a[1]) + (a[2] + a[3]);
        }
    }
    for k in (n4 * 4)..q[0].len() {
        let (x0, x1) = (x[0][k], x[1][k]);
        for i in 0..4 {
            let qv = q[i][k];
            out[i][0] += qv * x0;
            out[i][1] += qv * x1;
        }
    }
    out
}

#[inline(always)]
fn gram_nt_body(qs: &[f64], xs: &[f64], (qn, nr, d): (usize, usize, usize), out: &mut [f64]) {
    let mut qi = 0;
    while qi + 4 <= qn {
        let q4 = [
            &qs[qi * d..(qi + 1) * d],
            &qs[(qi + 1) * d..(qi + 2) * d],
            &qs[(qi + 2) * d..(qi + 3) * d],
            &qs[(qi + 3) * d..(qi + 4) * d],
        ];
        let mut rj = 0;
        while rj + 2 <= nr {
            let x2 = [&xs[rj * d..(rj + 1) * d], &xs[(rj + 1) * d..(rj + 2) * d]];
            let vals = dot_4x2(q4, x2);
            for (i, row_vals) in vals.iter().enumerate() {
                out[(qi + i) * nr + rj] = row_vals[0];
                out[(qi + i) * nr + rj + 1] = row_vals[1];
            }
            rj += 2;
        }
        if rj < nr {
            let xr = &xs[rj * d..(rj + 1) * d];
            for (i, qr) in q4.iter().enumerate() {
                out[(qi + i) * nr + rj] = dot_pair(qr, xr);
            }
        }
        qi += 4;
    }
    while qi < qn {
        let qr = &qs[qi * d..(qi + 1) * d];
        for rj in 0..nr {
            out[qi * nr + rj] = dot_pair(qr, &xs[rj * d..(rj + 1) * d]);
        }
        qi += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_pair_avx2(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = a.len();
    let (ap, bp) = (a.as_ptr(), b.as_ptr());
    let mut acc = [_mm256_setzero_pd(); 2];
    let mut j = 0usize;
    while j + 8 <= d {
        acc[0] = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(j)), _mm256_loadu_pd(bp.add(j)), acc[0]);
        acc[1] = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(j + 4)), _mm256_loadu_pd(bp.add(j + 4)), acc[1]);
        j += 8;
    }
    if j + 4 <= d {
        acc[0] = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(j)), _mm256_loadu_pd(bp.add(j)), acc[0]);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(acc[0], acc[1]));
    let mut s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while j < d {
        s += *ap.add(j) * *bp.add(j);
        j += 1;
    }
    s
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_4x2_avx2(q: [&[f64]; 4], x: [&[f64]; 2]) -> [[f64; 2]; 4] {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = q[0].len();
    let mut acc = [[_mm256_setzero_pd(); 2]; 4];
    let mut j = 0usize;
    while j + 4 <= d {
        let vx0 = _mm256_loadu_pd(x[0].as_ptr().add(j));
        let vx1 = _mm256_loadu_pd(x[1].as_ptr().add(j));
        for i in 0..4 {
            let vq = _mm256_loadu_pd(q[i].as_ptr().add(j));
            acc[i][0] = _mm256_fmadd_pd(vq, vx0, acc[i][0]);
            acc[i][1] = _mm256_fmadd_pd(vq, vx1, acc[i][1]);
        }
        j += 4;
    }
    let mut out = [[0.0f64; 2]; 4];
    let mut tmp = [0.0f64; 4];
    for i in 0..4 {
        for c in 0..2 {
            _mm256_storeu_pd(tmp.as_mut_ptr(), acc[i][c]);
            out[i][c] = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        }
    }
    while j < d {
        let (x0, x1) = (x[0][j], x[1][j]);
        for i in 0..4 {
            let qv = q[i][j];
            out[i][0] += qv * x0;
            out[i][1] += qv * x1;
        }
        j += 1;
    }
    out
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn gram_nt_avx2(qs: &[f64], xs: &[f64], (qn, nr, d): (usize, usize, usize), out: &mut [f64]) {
    let mut qi = 0;
    while qi + 4 <= qn {
        let q4 = [
            &qs[qi * d..(qi + 1) * d],
            &qs[(qi + 1) * d..(qi + 2) * d],
            &qs[(qi + 2) * d..(qi + 3) * d],
            &qs[(qi + 3) * d..(qi + 4) * d],
        ];
        let mut rj = 0;
        while rj + 2 <= nr {
            let x2 = [&xs[rj * d..(rj + 1) * d], &xs[(rj + 1) * d..(rj + 2) * d]];
            let vals = dot_4x2_avx2(q4, x2);
            for (i, row_vals) in vals.iter().enumerate() {
                out[(qi + i) * nr + rj] = row_vals[0];
                out[(qi + i) * nr + rj + 1] = row_vals[1];
            }
            rj += 2;
        }
        if rj < nr {
            let xr = &xs[rj * d..(rj + 1) * d];
            for (i, qr) in q4.iter().enumerate() {
                out[(qi + i) * nr + rj] = dot_pair_avx2(qr, xr);
            }
        }
        qi += 4;
    }
    while qi < qn {
        let qr = &qs[qi * d..(qi + 1) * d];
        for rj in 0..nr {
            out[qi * nr + rj] = dot_pair_avx2(qr, &xs[rj * d..(rj + 1) * d]);
        }
        qi += 1;
    }
}

pub(crate) fn gram_nt(qs: &[f64], xs: &[f64], shape: (usize, usize, usize), out: &mut [f64]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe { gram_nt_avx2(qs, xs, shape, out) };
        return;
    }
    gram_nt_body(qs, xs, shape, out);
}
