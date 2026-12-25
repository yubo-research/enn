use ndarray::ArrayView2;

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::gram::gram_nt;
use crate::lsm::exact_cols::{kth_sampled_bound, offer_candidates, score_cols_block, ColsScratch, KTH_SAMPLE_ROWS};
use crate::lsm::gram_cols::{half_norms, narrow_scan, transpose, BoundScan, COLS_MAX_DIM};
use crate::lsm::leaf::RowBatch;
use crate::lsm::route::copy_query_row;
use crate::lsm::topk::{TopK, TopKItem};
use crate::mmap_store::MmapColumnStore;

const GRAM_MIN_ROWS: usize = 16;
const GRAM_MIN_QUERIES: usize = 16;
const GRAM_MIN_DIM: usize = 8;
const GRAM_Q_BLOCK: usize = 128;
const GRAM_BLOCK_BYTES: usize = 256 << 10;

const PLAIN_ROW_NS: usize = 9;
pub(crate) fn separate_scan_ns(num_rows: usize, num_dim: usize) -> Option<usize> {
    (num_rows < GRAM_MIN_ROWS || num_dim < GRAM_MIN_DIM).then_some(num_rows * PLAIN_ROW_NS)
}

const COLS_Q_BLOCK: usize = 96;
const CENTER_SAMPLE_ROWS: usize = 256;

fn gram_q_block(nr: usize) -> usize {
    (GRAM_BLOCK_BYTES / (8 * nr.max(1))).clamp(4, GRAM_Q_BLOCK)
}

pub(crate) fn score_l0(l0: &RowBatch, query: &[f64], metric: &ScaledMetric, top: &mut TopK) {
    for i in 0..l0.len() {
        if let Some(dist) = metric.sq_dist_within(query, l0.x_row(i), top.limit()) {
            top.offer(l0.ids[i], dist, l0.y_row(i));
        }
    }
}

fn build_scaled_l0(l0: &RowBatch, metric: &ScaledMetric) -> Option<ScaledRows> {
    let (nr, d) = (l0.len(), l0.num_dim);
    let center = center_row((0..nr).map(|i| l0.x_row(i)), d);
    let mut x = vec![0.0f64; nr * d];
    let mut norms = vec![0.0f64; nr];
    for off in 0..nr {
        let norm = fill_scaled(&mut x[off * d..(off + 1) * d], l0.x_row(off), &center, metric);
        if !norm.is_finite() {
            return None;
        }
        norms[off] = norm;
    }
    Some(ScaledRows { x, norms, center })
}

fn score_l0_plain(
    l0: &RowBatch,
    queries: &ArrayView2<f64>,
    metric: &ScaledMetric,
    tops: &mut [TopK],
) {
    let mut q_row = vec![0.0f64; queries.ncols()];
    for (q, top) in tops.iter_mut().enumerate() {
        let q_slice = copy_query_row(queries.row(q), &mut q_row);
        score_l0(l0, q_slice, metric, top);
    }
}

pub(crate) fn score_l0_batch(
    l0: &RowBatch,
    queries: &ArrayView2<f64>,
    metric: &ScaledMetric,
    tops: &mut [TopK],
) {
    let (nr, d) = (l0.len(), queries.ncols());
    if nr == 0 {
        return;
    }
    if nr < GRAM_MIN_ROWS || queries.nrows() < GRAM_MIN_QUERIES || d < GRAM_MIN_DIM {
        score_l0_plain(l0, queries, metric, tops);
        return;
    }
    let Some(scaled) = build_scaled_l0(l0, metric) else {
        score_l0_plain(l0, queries, metric, tops);
        return;
    };
    let _ = run_gram_batch(
        nr,
        queries,
        metric,
        &scaled,
        tops,
        |q_slice, top| {
            score_l0(l0, q_slice, metric, top);
            Ok(())
        },
        |off, q_slice, top| {
            if let Some(dist) = metric.sq_dist_within(q_slice, l0.x_row(off), top.limit()) {
                top.offer(l0.ids[off], dist, l0.y_row(off));
            }
            Ok(())
        },
    );
}

pub(crate) fn own_row_position(
    train_x: &MmapColumnStore,
    candidates: &[TopKItem],
    query: &[f64],
    metric: &ScaledMetric,
    row_buf: &mut [f64],
) -> Result<Option<usize>, BpannError> {
    let mut within_eps = None;
    for (pos, item) in candidates.iter().enumerate() {
        train_x.read_row_into(item.row_id as usize, row_buf)?;
        if row_buf == query {
            return Ok(Some(pos));
        }
        if within_eps.is_none() && metric.is_same_point(query, row_buf) {
            within_eps = Some(pos);
        }
    }
    Ok(within_eps)
}

pub(crate) fn score_rows(
    (train_x, train_y): (&MmapColumnStore, &MmapColumnStore),
    rows: std::ops::Range<usize>,
    query: &[f64],
    metric: &ScaledMetric,
    top: &mut TopK,
) -> Result<(), BpannError> {
    for row in rows {
        let x = train_x.mmap_row_slice(row)?;
        if let Some(dist) = metric.sq_dist_within(query, x, top.limit()) {
            let y = train_y.mmap_row_slice(row)?;
            top.offer(row as u32, dist, y);
        }
    }
    Ok(())
}

fn fill_scaled(dst: &mut [f64], src: &[f64], center: &[f64], metric: &ScaledMetric) -> f64 {
    let mut norm = 0.0;
    if metric.scale().is_some() {
        for (((d, &s), &c), &inv) in dst.iter_mut().zip(src).zip(center).zip(metric.inv_scale()) {
            let v = (s - c) * inv;
            *d = v;
            norm += v * v;
        }
    } else {
        for ((d, &s), &c) in dst.iter_mut().zip(src).zip(center) {
            let v = s - c;
            *d = v;
            norm += v * v;
        }
    }
    norm
}

fn center_row<'a>(rows: impl Iterator<Item = &'a [f64]>, d: usize) -> Vec<f64> {
    let all: Vec<&[f64]> = rows.collect();
    let step = all.len().div_ceil(CENTER_SAMPLE_ROWS).max(1);
    let rows: Vec<&[f64]> = all.into_iter().step_by(step).collect();
    let mut col = Vec::with_capacity(rows.len());
    let center: Vec<f64> = (0..d)
        .map(|j| {
            col.clear();
            col.extend(rows.iter().map(|r| r[j]).filter(|v| v.is_finite()));
            if col.is_empty() {
                return 0.0;
            }
            let mid = col.len() / 2;
            *col.select_nth_unstable_by(mid, f64::total_cmp).1
        })
        .collect();
    center
}

struct ScaledRows {
    x: Vec<f64>,
    norms: Vec<f64>,
    center: Vec<f64>,
}

fn build_scaled_rows(
    train_x: &MmapColumnStore,
    rows: std::ops::Range<usize>,
    metric: &ScaledMetric,
) -> Result<Option<ScaledRows>, BpannError> {
    let nr = rows.len();
    let d = train_x.ncols;
    let raw = rows.clone().map(|row| train_x.mmap_row_slice(row)).collect::<Result<Vec<_>, _>>()?;
    let center = center_row(raw.iter().copied(), d);
    let mut x = vec![0.0f64; nr * d];
    let mut norms = vec![0.0f64; nr];
    for (off, rx) in raw.iter().enumerate() {
        let norm = fill_scaled(&mut x[off * d..(off + 1) * d], rx, &center, metric);
        if !norm.is_finite() {
            return Ok(None);
        }
        norms[off] = norm;
    }
    Ok(Some(ScaledRows { x, norms, center }))
}

fn score_rows_plain(
    stores: (&MmapColumnStore, &MmapColumnStore),
    rows: std::ops::Range<usize>,
    queries: &ArrayView2<f64>,
    metric: &ScaledMetric,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    let mut q_row = vec![0.0f64; queries.ncols()];
    for (q, top) in tops.iter_mut().enumerate() {
        let q_slice = copy_query_row(queries.row(q), &mut q_row);
        score_rows(stores, rows.clone(), q_slice, metric, top)?;
    }
    Ok(())
}

fn row_lower_bounds_from(base: usize, gram_row: &[f64], nx: &[f64], (nq_t, eps): (f64, f64), cutoff: f64, out: &mut Vec<(u32, f64)>) {
    for (i, (&g, &n)) in gram_row.iter().zip(nx).enumerate() {
        let sum_n = nq_t + n;
        let lb = (sum_n - 2.0 * g) - eps * sum_n;
        if lb <= cutoff {
            out.push(((base + i) as u32, lb));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_lower_bounds_avx2(gram_row: &[f64], nx: &[f64], (nq_t, eps): (f64, f64), cutoff: f64, out: &mut Vec<(u32, f64)>) {
    use std::arch::x86_64::*;
    let n = gram_row.len().min(nx.len());
    let (vq, veps, vcut, two) = (_mm256_set1_pd(nq_t), _mm256_set1_pd(eps), _mm256_set1_pd(cutoff), _mm256_set1_pd(2.0));
    let mut lbs = [0.0f64; 4];
    let mut i = 0;
    while i + 4 <= n {
        let g = _mm256_loadu_pd(gram_row.as_ptr().add(i));
        let sum_n = _mm256_add_pd(vq, _mm256_loadu_pd(nx.as_ptr().add(i)));
        let lb = _mm256_sub_pd(_mm256_sub_pd(sum_n, _mm256_mul_pd(two, g)), _mm256_mul_pd(veps, sum_n));
        let mut mask = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(lb, vcut));
        if mask != 0 {
            _mm256_storeu_pd(lbs.as_mut_ptr(), lb);
            while mask != 0 {
                let j = mask.trailing_zeros() as usize;
                out.push(((i + j) as u32, lbs[j]));
                mask &= mask - 1;
            }
        }
        i += 4;
    }
    row_lower_bounds_from(i, &gram_row[i..n], &nx[i..n], (nq_t, eps), cutoff, out);
}

fn rows_within(gram_row: &[f64], nx: &[f64], q: (f64, f64), cutoff: f64, out: &mut Vec<(u32, f64)>) {
    out.clear();
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe { row_lower_bounds_avx2(gram_row, nx, q, cutoff, out) };
        return;
    }
    row_lower_bounds_from(0, gram_row, nx, q, cutoff, out);
}

struct GramScratch {
    sample: Vec<f64>,
    candidates: Vec<(u32, f64)>,
}

fn sampled_cutoff(top: &TopK, nr: usize, sample: &mut Vec<f64>, mut ub_of_row: impl FnMut(usize) -> f64) -> f64 {
    let cutoff = top.limit();
    if top.k == 0 || nr < top.k {
        return cutoff;
    }
    let step = (nr / KTH_SAMPLE_ROWS.max(16 * top.k)).max(1);
    sample.clear();
    sample.extend((0..nr).step_by(step).map(&mut ub_of_row).filter(|ub| !ub.is_nan()));
    cutoff.min(kth_sampled_bound(sample, top.k))
}

fn score_gram_row(
    q_slice: &[f64],
    (gram_row, nx, nq_t, eps): (&[f64], &[f64], f64, f64),
    (scratch, top): (&mut GramScratch, &mut TopK),
    offer_row: &mut impl FnMut(usize, &[f64], &mut TopK) -> Result<(), BpannError>,
) -> Result<(), BpannError> {
    let cutoff = sampled_cutoff(top, gram_row.len(), &mut scratch.sample, |r| {
        let sum_n = nq_t + nx[r];
        (sum_n - 2.0 * gram_row[r]) + eps * sum_n
    });
    rows_within(gram_row, nx, (nq_t, eps), cutoff, &mut scratch.candidates);
    offer_candidates(q_slice, (&scratch.candidates, cutoff), top, offer_row)
}

fn run_gram_batch(
    nr: usize,
    queries: &ArrayView2<f64>,
    metric: &ScaledMetric,
    scaled: &ScaledRows,
    tops: &mut [TopK],
    mut fallback: impl FnMut(&[f64], &mut TopK) -> Result<(), BpannError>,
    mut offer_row: impl FnMut(usize, &[f64], &mut TopK) -> Result<(), BpannError>,
) -> Result<(), BpannError> {
    let d = queries.ncols();
    let eps = 16.0 * (d + 4) as f64 * f64::EPSILON;
    let mut q_row = vec![0.0f64; d];
    let xt = (d <= COLS_MAX_DIM).then(|| transpose(&scaled.x, nr, d));
    let hx = if xt.is_some() { half_norms(&scaled.norms, eps) } else { Vec::new() };
    let narrow = xt.as_ref().and_then(|xt| narrow_scan(xt, &scaled.norms, d));
    let q_block = if xt.is_some() { COLS_Q_BLOCK } else { gram_q_block(nr) };
    let mut qs = vec![0.0f64; q_block * d];
    let mut nq = vec![0.0f64; q_block];
    let mut gram = vec![0.0f64; if xt.is_some() { 0 } else { q_block * nr }];
    let mut scratch = GramScratch { sample: Vec::new(), candidates: Vec::new() };
    let k = tops.first().map_or(0, |t| t.k);
    let mut cols = xt.as_ref().map(|_| ColsScratch::new((&scaled.x, &scaled.norms), (nr, d), q_block, k));
    for q0 in (0..queries.nrows()).step_by(q_block) {
        let qn = (queries.nrows() - q0).min(q_block);
        let mut finite = true;
        for (t, norm_slot) in nq.iter_mut().enumerate().take(qn) {
            let q_slice = copy_query_row(queries.row(q0 + t), &mut q_row);
            *norm_slot = fill_scaled(&mut qs[t * d..(t + 1) * d], q_slice, &scaled.center, metric);
            finite &= norm_slot.is_finite();
        }
        if !finite {
            for t in 0..qn {
                let q_slice = copy_query_row(queries.row(q0 + t), &mut q_row);
                fallback(q_slice, &mut tops[q0 + t])?;
            }
            continue;
        }
        if let (Some(xt), Some(cols)) = (&xt, cols.as_mut()) {
            let scan = BoundScan { xt, nx: &scaled.norms, hx: &hx, nr, d, eps };
            score_cols_block((queries, q0, qn), (&qs, &nq), (&scan, narrow.as_ref()), (cols, tops), &mut offer_row)?;
            continue;
        }
        gram_nt(&qs[..qn * d], &scaled.x, (qn, nr, d), &mut gram[..qn * nr]);
        for (t, &nq_t) in nq.iter().enumerate().take(qn) {
            let q_slice = copy_query_row(queries.row(q0 + t), &mut q_row);
            let args = (&gram[t * nr..(t + 1) * nr], scaled.norms.as_slice(), nq_t, eps);
            score_gram_row(q_slice, args, (&mut scratch, &mut tops[q0 + t]), &mut offer_row)?;
        }
    }
    Ok(())
}

pub(crate) fn score_rows_batch(
    stores: (&MmapColumnStore, &MmapColumnStore),
    rows: std::ops::Range<usize>,
    queries: &ArrayView2<f64>,
    metric: &ScaledMetric,
    tops: &mut [TopK],
) -> Result<(), BpannError> {
    let (nr, d) = (rows.len(), queries.ncols());
    stores.0.prefetch_row_range(rows.clone());
    stores.1.prefetch_row_range(rows.clone());
    if nr < GRAM_MIN_ROWS || queries.nrows() < GRAM_MIN_QUERIES || d < GRAM_MIN_DIM {
        return score_rows_plain(stores, rows, queries, metric, tops);
    }
    let Some(scaled) = build_scaled_rows(stores.0, rows.clone(), metric)? else {
        return score_rows_plain(stores, rows, queries, metric, tops);
    };
    let row_start = rows.start;
    run_gram_batch(
        nr,
        queries,
        metric,
        &scaled,
        tops,
        |q_slice, top| score_rows(stores, rows.clone(), q_slice, metric, top),
        |off, q_slice, top| {
            let row = row_start + off;
            let rx = stores.0.mmap_row_slice(row)?;
            if let Some(dist) = metric.sq_dist_within(q_slice, rx, top.limit()) {
                let ry = stores.1.mmap_row_slice(row)?;
                top.offer(row as u32, dist, ry);
            }
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;
    use tempfile::TempDir;

    use super::{score_rows_batch, score_rows_plain};
    use crate::distance::ScaledMetric;
    use crate::lsm::topk::TopK;
    use crate::mmap_store::MmapColumnStore;

    fn assert_batch_matches_plain(x: &Array2<f64>, q: &Array2<f64>, metric: &ScaledMetric, k: usize) {
        let dir = TempDir::new().unwrap();
        let (n, d) = x.dim();
        let mut sx = MmapColumnStore::mmap_open_or_create(dir.path().join("x.bin"), d, None).unwrap();
        let mut sy = MmapColumnStore::mmap_open_or_create(dir.path().join("y.bin"), 1, None).unwrap();
        let y = Array2::from_shape_fn((n, 1), |(i, _)| i as f64);
        sx.mmap_append(&x.view()).unwrap();
        sy.mmap_append(&y.view()).unwrap();
        let mut t_batch: Vec<TopK> = (0..q.nrows()).map(|_| TopK::new(k)).collect();
        let mut t_plain: Vec<TopK> = (0..q.nrows()).map(|_| TopK::new(k)).collect();
        score_rows_batch((&sx, &sy), 0..n, &q.view(), metric, &mut t_batch).unwrap();
        score_rows_plain((&sx, &sy), 0..n, &q.view(), metric, &mut t_plain).unwrap();
        for (i, (a, b)) in t_batch.into_iter().zip(t_plain).enumerate() {
            let ra = a.resolve(|_| Ok::<f64, ()>(0.0)).unwrap();
            let rb = b.resolve(|_| Ok::<f64, ()>(0.0)).unwrap();
            assert_eq!(ra, rb, "query {i}");
        }
    }

    #[test]
    fn score_rows_batch_matches_scalar_scan_on_random_and_monotone_data() {
        for d in [super::GRAM_MIN_DIM, 10, 64] {
            batch_matches_scalar_scan_at_dim(d, 128);
        }
        batch_matches_scalar_scan_at_dim(10, 1_100);
    }

    fn batch_matches_scalar_scan_at_dim(d: usize, n: usize) {
        let (nq, k) = (32, 10);
        let mut st = 19u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let x_rand = Array2::from_shape_fn((n, d), |_| next());
        let q_rand = Array2::from_shape_fn((nq, d), |_| next());
        let x_mono = Array2::from_shape_fn((n, d), |(i, j)| (n - i) as f64 * 0.05 + next() * 0.01 + j as f64 * 1e-3);
        let q_mono = Array2::from_shape_fn((nq, d), |(_, j)| next() * 0.01 + j as f64 * 1e-3);
        let scale: Vec<f64> = (0..d).map(|j| if j < 5 { 0.1 } else { 10.0 }).collect();
        for metric in [ScaledMetric::unscaled(d), ScaledMetric::scaled(&scale)] {
            assert_batch_matches_plain(&x_rand, &q_rand, &metric, k);
            assert_batch_matches_plain(&x_mono, &q_mono, &metric, k);
        }
    }

    #[test]
    fn score_rows_batch_handles_outliers_cancellation_and_non_finite() {
        let (n, nq, d, k) = (80, 20, 40, 5);
        let mut x = Array2::from_shape_fn((n, d), |(i, j)| 1e6 + (i as f64) * 1e-6 + (j as f64) * 1e-9);
        let mut q = Array2::from_shape_fn((nq, d), |(i, j)| 1e6 + (i as f64) * 1.5e-6 + (j as f64) * 1e-9);
        let metric = ScaledMetric::unscaled(d);
        assert_batch_matches_plain(&x, &q, &metric, k);
        q[[0, 0]] = 1e200;
        assert_batch_matches_plain(&x, &q, &metric, k);
        x[[0, 0]] = 1e200;
        q[[0, 0]] = 1e6;
        assert_batch_matches_plain(&x, &q, &metric, k);
    }

    #[test]
    fn score_l0_batch_matches_scalar_across_small_and_gram_sizes() {
        use super::{score_l0_batch, score_l0_plain};
        use crate::lsm::leaf::RowBatch;
        let mut st = 77u64;
        let mut next = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        let (d, nq, k) = (64, 24, 10);
        let q = Array2::from_shape_fn((nq, d), |_| next());
        let scale: Vec<f64> = (0..d).map(|j| if j < 6 { 0.2 } else { 5.0 }).collect();
        for nr in [0usize, 1, 15, 16, 32, 63] {
            let mut l0 = RowBatch::with_capacity(d, 1, nr);
            for i in 0..nr {
                let x: Vec<f64> = (0..d).map(|_| next()).collect();
                l0.push((100 + i) as u32, &x, &[i as f64]);
            }
            for metric in [ScaledMetric::unscaled(d), ScaledMetric::scaled(&scale)] {
                let mut t_b: Vec<TopK> = (0..nq).map(|_| TopK::new(k)).collect();
                let mut t_p: Vec<TopK> = (0..nq).map(|_| TopK::new(k)).collect();
                score_l0_batch(&l0, &q.view(), &metric, &mut t_b);
                score_l0_plain(&l0, &q.view(), &metric, &mut t_p);
                for (i, (a, b)) in t_b.into_iter().zip(t_p).enumerate() {
                    assert_eq!(
                        a.resolve(|_| Ok::<f64, ()>(0.0)).unwrap(),
                        b.resolve(|_| Ok::<f64, ()>(0.0)).unwrap(),
                        "nr={nr} q={i}"
                    );
                }
            }
        }
    }
}
