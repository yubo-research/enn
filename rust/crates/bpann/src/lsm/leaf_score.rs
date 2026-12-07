use crate::distance::HeavyDims;
use crate::lsm::leaf::LeafLayout;
use crate::lsm::leaf_simd::{coded_sq_dist_scalar, query_frame_scalar};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::lsm::leaf_simd::{
    coded_sq_dist_avx2, coded_sq_dist_pair_avx2, decode_header_avx2, query_frame_avx2,
};
use crate::lsm::quant;
use crate::lsm::topk::{Bounds, TopK};

#[inline(always)]
fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[inline(always)]
fn get_f64(buf: &[u8], off: usize) -> f64 {
    f64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

pub(crate) struct LeafScratch {
    pub(crate) count: usize,
    center: Vec<f64>,
    half_scaled: Vec<f64>,
    step: Vec<f64>,
    q_rel: Vec<f64>,
    y_buf: Vec<f64>,
    dists: Vec<f64>,
    ord: Vec<f64>,
    err: f64,
}

impl LeafScratch {
    pub(crate) fn new(num_dim: usize, num_metrics: usize) -> Self {
        Self {
            count: 0,
            center: vec![0.0; num_dim],
            half_scaled: vec![0.0; num_dim],
            step: vec![0.0; num_dim],
            q_rel: vec![0.0; num_dim],
            y_buf: vec![0.0; num_metrics],
            dists: Vec::with_capacity(128),
            ord: Vec::with_capacity(128),
            err: 0.0,
        }
    }

    pub(crate) fn decode_header(&mut self, layout: &LeafLayout, buf: &[u8], inv_scale: &[f64]) {
        let d = layout.num_dim;
        self.count = get_u32(buf, 0) as usize;
        if self.count == 0 {
            self.err = 0.0;
            return;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if d >= 8 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let dst = (&mut self.center[..d], &mut self.half_scaled[..d], &mut self.step[..d]);
            let err2 = unsafe { decode_header_avx2(buf, d, layout.f32_half, inv_scale, dst) };
            self.err = quant::leaf_dist_err(err2);
            return;
        }
        let mut err2 = 0.0f64;
        let payload = &buf[4..layout.header_bytes];
        for (j, &inv) in inv_scale.iter().enumerate().take(d) {
            let c = get_f64(buf, 4 + j * 8);
            let h = LeafLayout::read_half_from_payload(payload, d, j);
            self.center[j] = c;
            self.half_scaled[j] = h * inv;
            let st = quant::step(h) * inv;
            self.step[j] = st;
            err2 += st * st;
        }
        self.err = quant::leaf_dist_err(err2);
    }

    #[inline(always)]
    fn box_gap_sq(&self, j: usize, query: &[f64], inv_scale: &[f64]) -> f64 {
        let rel = (query[j] - self.center[j]) * inv_scale[j];
        let gap = (rel.abs() - self.half_scaled[j]).max(0.0);
        gap * gap
    }
}

#[inline(always)]
fn offer_leaf_row(
    layout: &LeafLayout,
    buf: &[u8],
    x_off: usize,
    row_id: u32,
    bounds: Bounds,
    unique: bool,
    (top, y_buf): (&mut TopK, &mut [f64]),
) {
    let y_slice: &[f64] = if layout.inline_y {
        let y_off = x_off + 2 * layout.num_dim;
        for (j, yv) in y_buf.iter_mut().enumerate() {
            *yv = get_f64(buf, y_off + j * 8);
        }
        y_buf
    } else {
        &[]
    };
    if unique {
        top.offer_bounded_unique(row_id, bounds, y_slice);
    } else {
        top.offer_bounded(row_id, bounds, y_slice);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn compute_leaf_dists_avx2(
    layout: &LeafLayout,
    buf: &[u8],
    scratch: &mut LeafScratch,
    query: &[f64],
    inv_scale: &[f64],
    limit: f64,
) -> bool {
    let box_lb = query_frame_avx2(
        query,
        &scratch.center,
        &scratch.half_scaled,
        inv_scale,
        &mut scratch.q_rel,
    );
    if box_lb > limit {
        return false;
    }
    let count = scratch.count;
    let d2 = 2 * layout.num_dim;
    let stride = layout.row_bytes;
    scratch.dists.resize(count, 0.0);
    let mut off = layout.header_bytes;
    let mut i = 0usize;
    while i + 2 <= count {
        let c0 = &buf[off + 4..off + 4 + d2];
        let c1 = &buf[off + stride + 4..off + stride + 4 + d2];
        let (da, db) = coded_sq_dist_pair_avx2(c0, c1, &scratch.q_rel, &scratch.step);
        scratch.dists[i] = da;
        scratch.dists[i + 1] = db;
        off += 2 * stride;
        i += 2;
    }
    if i < count {
        let c0 = &buf[off + 4..off + 4 + d2];
        scratch.dists[i] = coded_sq_dist_avx2(c0, &scratch.q_rel, &scratch.step);
    }
    true
}

fn offer_filtered_dists(layout: &LeafLayout, buf: &[u8], scratch: &mut LeafScratch, top: &mut TopK) {
    let count = scratch.count;
    let err = scratch.err;
    let unique = top.is_empty();
    let mut cached_limit = top.limit();
    if unique && top.k > 0 && count > top.k {
        scratch.ord.clear();
        scratch.ord.extend_from_slice(&scratch.dists[..count]);
        let (_, &mut kth, _) = scratch.ord.select_nth_unstable_by(top.k - 1, f64::total_cmp);
        if kth.is_finite() {
            cached_limit = Bounds::quantised(kth, err).ub;
        }
    }
    let mut admit = Bounds::admit_limit(cached_limit, err);
    let mut off = layout.header_bytes;
    for i in 0..count {
        let dist = scratch.dists[i];
        if dist <= admit {
            let row_id = get_u32(buf, off);
            let bounds = Bounds::quantised(dist, err);
            offer_leaf_row(layout, buf, off + 4, row_id, bounds, unique, (top, &mut scratch.y_buf));
            let new_limit = top.limit();
            if new_limit < cached_limit {
                cached_limit = new_limit;
                admit = Bounds::admit_limit(cached_limit, err);
            }
        }
        off += layout.row_bytes;
    }
}

#[inline(never)]
pub(crate) fn score_decoded_leaf(
    layout: &LeafLayout,
    scratch: &mut LeafScratch,
    buf: &[u8],
    query: &[f64],
    inv_scale: &[f64],
    heavy: &HeavyDims,
    top: &mut TopK,
) {
    if scratch.count == 0 {
        return;
    }
    if !scratch.err.is_finite() {
        let unique = top.is_empty();
        let bounds = Bounds { dist: 0.0, lb: 0.0, ub: f64::INFINITY };
        let mut off = layout.header_bytes;
        for _ in 0..scratch.count {
            let row_id = get_u32(buf, off);
            offer_leaf_row(layout, buf, off + 4, row_id, bounds, unique, (top, &mut scratch.y_buf));
            off += layout.row_bytes;
        }
        return;
    }
    let limit = top.limit();
    if heavy.exceeds(limit, |j| scratch.box_gap_sq(j, query, inv_scale)) {
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        let keep = unsafe { compute_leaf_dists_avx2(layout, buf, scratch, query, inv_scale, limit) };
        if keep {
            offer_filtered_dists(layout, buf, scratch, top);
        }
        return;
    }
    let box_lb = query_frame_scalar(
        query,
        &scratch.center,
        &scratch.half_scaled,
        inv_scale,
        &mut scratch.q_rel,
    );
    if box_lb > limit {
        return;
    }
    let count = scratch.count;
    let d2 = 2 * layout.num_dim;
    scratch.dists.resize(count, 0.0);
    let mut off = layout.header_bytes;
    for i in 0..count {
        let coded = &buf[off + 4..off + 4 + d2];
        scratch.dists[i] = coded_sq_dist_scalar(coded, &scratch.q_rel, &scratch.step);
        off += layout.row_bytes;
    }
    offer_filtered_dists(layout, buf, scratch, top);
}

#[inline(never)]
pub fn score_leaf(
    layout: &LeafLayout,
    buf: &[u8],
    query: &[f64],
    inv_scale: &[f64],
    heavy: &HeavyDims,
    top: &mut TopK,
) {
    let mut scratch = LeafScratch::new(layout.num_dim, layout.num_metrics);
    scratch.decode_header(layout, buf, inv_scale);
    score_decoded_leaf(layout, &mut scratch, buf, query, inv_scale, heavy, top);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_coded_sq_dist_matches_scalar_across_tail_lengths() {
        let mut st = 12345u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for d in [1usize, 3, 4, 7, 8, 9, 15, 16, 17, 100, 103] {
            let mut c0 = Vec::with_capacity(2 * d);
            let mut c1 = Vec::with_capacity(2 * d);
            let mut rel = Vec::with_capacity(d);
            let mut step = Vec::with_capacity(d);
            for _ in 0..d {
                c0.extend_from_slice(&((next() * 32767.0) as i16).to_le_bytes());
                c1.extend_from_slice(&((next() * 32767.0) as i16).to_le_bytes());
                rel.push(next() * 5.0);
                step.push(next().abs() * 1e-4);
            }
            let s0 = coded_sq_dist_scalar(&c0, &rel, &step);
            let s1 = coded_sq_dist_scalar(&c1, &rel, &step);
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let a0 = unsafe { coded_sq_dist_avx2(&c0, &rel, &step) };
                let (p0, p1) = unsafe { coded_sq_dist_pair_avx2(&c0, &c1, &rel, &step) };
                assert!((a0 - s0).abs() <= 1e-11 * s0.max(1.0), "d={d} a0={a0} s0={s0}");
                assert!((p0 - s0).abs() <= 1e-11 * s0.max(1.0), "d={d} p0={p0} s0={s0}");
                assert!((p1 - s1).abs() <= 1e-11 * s1.max(1.0), "d={d} p1={p1} s1={s1}");
            }
        }
    }

    #[test]
    fn score_decoded_leaf_matches_exact_ordering_across_counts_and_prefilled_top() {
        let mut st = 54321u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let (d, m, k) = (100, 1, 10);
        let layout = LeafLayout::new(d, m);
        assert_eq!(layout.page_bytes, 16_384);
        assert!(layout.capacity >= 64);
        for count in [0usize, 1, 5, 10, 11, 50, layout.capacity] {
            let mut batch = crate::lsm::leaf::RowBatch::with_capacity(d, m, count);
            for i in 0..count {
                let x: Vec<f64> = (0..d).map(|_| next()).collect();
                batch.push(i as u32, &x, &[i as f64 * 0.5]);
            }
            let mut buf = vec![0u8; layout.page_bytes];
            let indices: Vec<usize> = (0..count).collect();
            crate::lsm::leaf::pack_leaf(&layout, &batch, &indices, &mut buf);
            let q: Vec<f64> = (0..d).map(|_| next()).collect();
            let inv: Vec<f64> = (0..d).map(|j| if j < 8 { 5.0 } else { 0.5 }).collect();
            let heavy = HeavyDims::new(&inv);
            let mut top = TopK::new(k);
            score_leaf(&layout, &buf, &q, &inv, &heavy, &mut top);
            let got = top
                .resolve(|id| {
                    let rx = batch.x_row(id as usize);
                    let dist: f64 = q.iter().zip(rx).zip(&inv).map(|((a, b), iv)| ((a - b) * iv).powi(2)).sum();
                    Ok::<f64, ()>(dist)
                })
                .unwrap();
            let mut want: Vec<(u32, f64)> = (0..count)
                .map(|i| {
                    let rx = batch.x_row(i);
                    let dist: f64 = q.iter().zip(rx).zip(&inv).map(|((a, b), iv)| ((a - b) * iv).powi(2)).sum();
                    (i as u32, dist)
                })
                .collect();
            want.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            want.truncate(k);
            assert_eq!(got.len(), want.len(), "count={count}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.0, w.0, "count={count}");
                assert_eq!(g.2, vec![f64::from(w.0) * 0.5], "count={count}");
            }
        }
    }

    #[test]
    fn high_dim_f32_half_leaf_matches_exact_including_f32_overflow_outliers() {
        let (d, m, k) = (1_000, 1, 5);
        let layout = LeafLayout::new(d, m);
        assert!(layout.f32_half);
        assert_eq!(layout.page_bytes, 44 * 1024);
        assert_eq!(layout.capacity, 16);
        let mut st = 999u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        for outlier in [false, true] {
            let mut batch = crate::lsm::leaf::RowBatch::with_capacity(d, m, layout.capacity);
            for i in 0..layout.capacity {
                let mut x: Vec<f64> = (0..d).map(|_| next()).collect();
                if outlier && i == 0 {
                    x[0] = 1e200;
                }
                batch.push(i as u32, &x, &[i as f64]);
            }
            let mut buf = vec![0u8; layout.page_bytes];
            let indices: Vec<usize> = (0..layout.capacity).collect();
            crate::lsm::leaf::pack_leaf(&layout, &batch, &indices, &mut buf);
            let q: Vec<f64> = (0..d).map(|_| next()).collect();
            let inv = vec![1.0; d];
            let heavy = HeavyDims::new(&inv);
            let mut top = TopK::new(k);
            score_leaf(&layout, &buf, &q, &inv, &heavy, &mut top);
            let got = top
                .resolve(|id| {
                    let rx = batch.x_row(id as usize);
                    Ok::<f64, ()>(q.iter().zip(rx).map(|(a, b)| (a - b) * (a - b)).sum())
                })
                .unwrap();
            let mut want: Vec<(u32, f64)> = (0..layout.capacity)
                .map(|i| {
                    let rx = batch.x_row(i);
                    (i as u32, q.iter().zip(rx).map(|(a, b)| (a - b) * (a - b)).sum())
                })
                .collect();
            want.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            want.truncate(k);
            assert_eq!(got.iter().map(|r| r.0).collect::<Vec<_>>(), want.iter().map(|r| r.0).collect::<Vec<_>>());
        }
    }
}
