pub(crate) const COLS_MAX_DIM: usize = 16;

const QB: usize = 4;
const RB: usize = 16;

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
fn tile<const Q: usize>(qs: [&[f64]; Q], xt: &[f64], nr: usize, r0: usize, out: &mut [f64]) {
    let d = qs[0].len();
    let mut acc = [[0.0f64; RB]; Q];
    for j in 0..d {
        let col: &[f64; RB] = xt[j * nr + r0..j * nr + r0 + RB].try_into().expect("RB slice");
        for (a, q) in acc.iter_mut().zip(qs.iter()) {
            let qv = q[j];
            for (s, &x) in a.iter_mut().zip(col.iter()) {
                *s += qv * x;
            }
        }
    }
    for (i, a) in acc.iter().enumerate() {
        out[i * nr + r0..i * nr + r0 + RB].copy_from_slice(a);
    }
}

#[inline(always)]
fn tail(q: &[f64], xt: &[f64], nr: usize, r: usize) -> f64 {
    q.iter().enumerate().fold(0.0, |s, (j, &qv)| s + qv * xt[j * nr + r])
}

#[inline(always)]
fn queries_block<const Q: usize>(qs: [&[f64]; Q], xt: &[f64], nr: usize, out: &mut [f64]) {
    let mut r0 = 0;
    while r0 + RB <= nr {
        tile::<Q>(qs, xt, nr, r0, out);
        r0 += RB;
    }
    for r in r0..nr {
        for (i, q) in qs.iter().enumerate() {
            out[i * nr + r] = tail(q, xt, nr, r);
        }
    }
}

#[inline(always)]
fn gram_cols_body(qs: &[f64], xt: &[f64], (qn, nr, d): (usize, usize, usize), out: &mut [f64]) {
    let mut qi = 0;
    while qi + QB <= qn {
        let q4: [&[f64]; QB] = std::array::from_fn(|i| &qs[(qi + i) * d..(qi + i + 1) * d]);
        queries_block::<QB>(q4, xt, nr, &mut out[qi * nr..(qi + QB) * nr]);
        qi += QB;
    }
    while qi < qn {
        queries_block::<1>([&qs[qi * d..(qi + 1) * d]], xt, nr, &mut out[qi * nr..(qi + 1) * nr]);
        qi += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn gram_cols_avx2(qs: &[f64], xt: &[f64], shape: (usize, usize, usize), out: &mut [f64]) {
    gram_cols_body(qs, xt, shape, out);
}

pub(crate) fn gram_cols(qs: &[f64], xt: &[f64], shape: (usize, usize, usize), out: &mut [f64]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        unsafe { gram_cols_avx2(qs, xt, shape, out) };
        return;
    }
    gram_cols_body(qs, xt, shape, out);
}

#[cfg(test)]
mod tests {
    use super::{gram_cols, transpose};

    #[test]
    fn gram_cols_matches_direct_dot_products() {
        let mut st = 5u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for &(qn, nr, d) in &[(1, 1, 1), (3, 15, 2), (4, 16, 10), (9, 37, 10), (13, 70, 16)] {
            let qs: Vec<f64> = (0..qn * d).map(|_| next()).collect();
            let xs: Vec<f64> = (0..nr * d).map(|_| next()).collect();
            let mut out = vec![f64::NAN; qn * nr];
            gram_cols(&qs, &transpose(&xs, nr, d), (qn, nr, d), &mut out);
            for i in 0..qn {
                for r in 0..nr {
                    let want: f64 = (0..d).map(|j| qs[i * d + j] * xs[r * d + j]).sum();
                    assert!((out[i * nr + r] - want).abs() <= 1e-12, "({qn},{nr},{d}) q{i} r{r}");
                }
            }
        }
    }
}
