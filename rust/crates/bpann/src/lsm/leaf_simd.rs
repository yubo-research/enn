use crate::lsm::quant;

#[inline(always)]
fn get_f64(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

#[inline(always)]
pub(crate) fn coded_sq_dist_scalar(coded: &[u8], rel_query: &[f64], step: &[f64]) -> f64 {
    const LANES: usize = 4;
    let mut acc = [0.0f64; LANES];
    let cc = coded.chunks_exact(2 * LANES);
    let rc = rel_query.chunks_exact(LANES);
    let sc = step.chunks_exact(LANES);
    let (cr, rr, sr) = (cc.remainder(), rc.remainder(), sc.remainder());
    for ((cb, rb), sb) in cc.zip(rc).zip(sc) {
        for l in 0..LANES {
            let q = f64::from(i16::from_le_bytes([cb[2 * l], cb[2 * l + 1]]));
            let delta = rb[l] - q * sb[l];
            acc[l] += delta * delta;
        }
    }
    let mut dist = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for ((pair, &rel), &st) in cr.chunks_exact(2).zip(rr).zip(sr) {
        let q = f64::from(i16::from_le_bytes([pair[0], pair[1]]));
        let delta = rel - q * st;
        dist += delta * delta;
    }
    dist
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn coded_sq_dist_avx2(coded: &[u8], rel_query: &[f64], step: &[f64]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = rel_query.len();
    let mut acc = [_mm256_setzero_pd(); 2];
    let (cp, rp, sp) = (coded.as_ptr(), rel_query.as_ptr(), step.as_ptr());
    let mut j = 0usize;
    while j + 8 <= d {
        let raw = _mm_loadu_si128(cp.add(j * 2) as *const __m128i);
        let d0 = _mm256_fnmadd_pd(
            _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(raw)),
            _mm256_loadu_pd(sp.add(j)),
            _mm256_loadu_pd(rp.add(j)),
        );
        let d1 = _mm256_fnmadd_pd(
            _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_unpackhi_epi64(raw, raw))),
            _mm256_loadu_pd(sp.add(j + 4)),
            _mm256_loadu_pd(rp.add(j + 4)),
        );
        acc[0] = _mm256_fmadd_pd(d0, d0, acc[0]);
        acc[1] = _mm256_fmadd_pd(d1, d1, acc[1]);
        j += 8;
    }
    if j + 4 <= d {
        let raw = _mm_loadl_epi64(cp.add(j * 2) as *const __m128i);
        let d0 = _mm256_fnmadd_pd(
            _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(raw)),
            _mm256_loadu_pd(sp.add(j)),
            _mm256_loadu_pd(rp.add(j)),
        );
        acc[0] = _mm256_fmadd_pd(d0, d0, acc[0]);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(acc[0], acc[1]));
    let mut dist = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while j < d {
        let q = f64::from(i16::from_le_bytes([*cp.add(2 * j), *cp.add(2 * j + 1)]));
        let delta = *rp.add(j) - q * *sp.add(j);
        dist += delta * delta;
        j += 1;
    }
    dist
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn coded_sq_dist_pair_avx2(
    c0: &[u8],
    c1: &[u8],
    rel_query: &[f64],
    step: &[f64],
) -> (f64, f64) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = rel_query.len();
    let mut acc = [[_mm256_setzero_pd(); 2]; 2];
    let ptrs = [c0.as_ptr(), c1.as_ptr()];
    let (rp, sp) = (rel_query.as_ptr(), step.as_ptr());
    let mut j = 0usize;
    while j + 8 <= d {
        let s0 = _mm256_loadu_pd(sp.add(j));
        let r0 = _mm256_loadu_pd(rp.add(j));
        let s1 = _mm256_loadu_pd(sp.add(j + 4));
        let r1 = _mm256_loadu_pd(rp.add(j + 4));
        for k in 0..2 {
            let raw = _mm_loadu_si128(ptrs[k].add(j * 2) as *const __m128i);
            let d0 = _mm256_fnmadd_pd(_mm256_cvtepi32_pd(_mm_cvtepi16_epi32(raw)), s0, r0);
            let d1 = _mm256_fnmadd_pd(
                _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_unpackhi_epi64(raw, raw))),
                s1,
                r1,
            );
            acc[k][0] = _mm256_fmadd_pd(d0, d0, acc[k][0]);
            acc[k][1] = _mm256_fmadd_pd(d1, d1, acc[k][1]);
        }
        j += 8;
    }
    if j + 4 <= d {
        let s0 = _mm256_loadu_pd(sp.add(j));
        let r0 = _mm256_loadu_pd(rp.add(j));
        for k in 0..2 {
            let raw = _mm_loadl_epi64(ptrs[k].add(j * 2) as *const __m128i);
            let d0 = _mm256_fnmadd_pd(_mm256_cvtepi32_pd(_mm_cvtepi16_epi32(raw)), s0, r0);
            acc[k][0] = _mm256_fmadd_pd(d0, d0, acc[k][0]);
        }
        j += 4;
    }
    let mut out = [0.0f64; 2];
    let mut tmp = [0.0f64; 4];
    for k in 0..2 {
        _mm256_storeu_pd(tmp.as_mut_ptr(), _mm256_add_pd(acc[k][0], acc[k][1]));
        out[k] = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    }
    while j < d {
        let (rv, sv) = (*rp.add(j), *sp.add(j));
        for k in 0..2 {
            let q = f64::from(i16::from_le_bytes([*ptrs[k].add(2 * j), *ptrs[k].add(2 * j + 1)]));
            let diff = rv - q * sv;
            out[k] += diff * diff;
        }
        j += 1;
    }
    (out[0], out[1])
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn decode_header_avx2(
    buf: &[u8],
    d: usize,
    f32_half: bool,
    inv_scale: &[f64],
    (center, half_scaled, step): (&mut [f64], &mut [f64], &mut [f64]),
) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let inv_q = _mm256_set1_pd(1.0 / quant::Q_MAX);
    let mut err_acc = _mm256_setzero_pd();
    let cp = buf.as_ptr().add(4) as *const f64;
    let hp64 = buf.as_ptr().add(4 + d * 8) as *const f64;
    let hp32 = buf.as_ptr().add(4 + d * 8) as *const f32;
    let ip = inv_scale.as_ptr();
    let mut j = 0usize;
    while j + 4 <= d {
        let hv = if f32_half {
            _mm256_cvtps_pd(_mm_loadu_ps(hp32.add(j)))
        } else {
            _mm256_loadu_pd(hp64.add(j))
        };
        let hs = _mm256_mul_pd(hv, _mm256_loadu_pd(ip.add(j)));
        let st = _mm256_mul_pd(hs, inv_q);
        _mm256_storeu_pd(center.as_mut_ptr().add(j), _mm256_loadu_pd(cp.add(j)));
        _mm256_storeu_pd(half_scaled.as_mut_ptr().add(j), hs);
        _mm256_storeu_pd(step.as_mut_ptr().add(j), st);
        err_acc = _mm256_fmadd_pd(st, st, err_acc);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), err_acc);
    let mut err2 = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    let payload = &buf[4..];
    while j < d {
        let h = crate::lsm::leaf::LeafLayout::read_half_from_payload(payload, d, j);
        let inv = *ip.add(j);
        center[j] = get_f64(buf, 4 + j * 8);
        half_scaled[j] = h * inv;
        let st = quant::step(h) * inv;
        step[j] = st;
        err2 += st * st;
        j += 1;
    }
    err2
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn query_frame_avx2(
    query: &[f64],
    center: &[f64],
    half_scaled: &[f64],
    inv_scale: &[f64],
    qr: &mut [f64],
) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let d = qr.len();
    let zero = _mm256_setzero_pd();
    let sign_mask = _mm256_set1_pd(-0.0);
    let mut acc = zero;
    let mut j = 0usize;
    while j + 4 <= d {
        let rel = _mm256_mul_pd(
            _mm256_sub_pd(_mm256_loadu_pd(query.as_ptr().add(j)), _mm256_loadu_pd(center.as_ptr().add(j))),
            _mm256_loadu_pd(inv_scale.as_ptr().add(j)),
        );
        _mm256_storeu_pd(qr.as_mut_ptr().add(j), rel);
        let gap = _mm256_max_pd(
            _mm256_sub_pd(_mm256_andnot_pd(sign_mask, rel), _mm256_loadu_pd(half_scaled.as_ptr().add(j))),
            zero,
        );
        acc = _mm256_fmadd_pd(gap, gap, acc);
        j += 4;
    }
    let mut tmp = [0.0f64; 4];
    _mm256_storeu_pd(tmp.as_mut_ptr(), acc);
    let mut box_lb = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    while j < d {
        let rel = (query[j] - center[j]) * inv_scale[j];
        qr[j] = rel;
        let gap = (rel.abs() - half_scaled[j]).max(0.0);
        box_lb += gap * gap;
        j += 1;
    }
    box_lb
}

pub(crate) fn query_frame_scalar(
    query: &[f64],
    center: &[f64],
    half_scaled: &[f64],
    inv_scale: &[f64],
    qr: &mut [f64],
) -> f64 {
    let mut box_lb = 0.0f64;
    for j in 0..qr.len() {
        let rel = (query[j] - center[j]) * inv_scale[j];
        qr[j] = rel;
        let gap = (rel.abs() - half_scaled[j]).max(0.0);
        box_lb += gap * gap;
    }
    box_lb
}
