use ndarray::ArrayView2;

use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::lsm::gram::gram_nt;
use crate::lsm::gram_cols::{gram_cols, transpose, COLS_MAX_DIM};
use crate::lsm::leaf::RowBatch;
use crate::lsm::route::copy_query_row;
use crate::lsm::topk::{TopK, TopKItem};
use crate::mmap_store::MmapColumnStore;

const GRAM_MIN_ROWS: usize = 16;
const GRAM_MIN_QUERIES: usize = 16;
const GRAM_MIN_DIM: usize = 8;
const GRAM_Q_BLOCK: usize = 128;
const GRAM_BLOCK_BYTES: usize = 256 << 10;

const KTH_SAMPLE_ROWS: usize = 256;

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
    let mut x = vec![0.0f64; nr * d];
    let mut norms = vec![0.0f64; nr];
    for off in 0..nr {
        let norm = fill_scaled(&mut x[off * d..(off + 1) * d], l0.x_row(off), metric);
        if !norm.is_finite() {
            return None;
        }
        norms[off] = norm;
    }
    Some(ScaledRows { x, norms })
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

fn fill_scaled(dst: &mut [f64], src: &[f64], metric: &ScaledMetric) -> f64 {
    let mut norm = 0.0;
    if metric.scale().is_some() {
        for ((d, &s), &inv) in dst.iter_mut().zip(src).zip(metric.inv_scale()) {
            let v = s * inv;
            *d = v;
            norm += v * v;
        }
    } else {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s;
            norm += s * s;
        }
    }
    norm
}

struct ScaledRows {
    x: Vec<f64>,
    norms: Vec<f64>,
}

fn build_scaled_rows(
    train_x: &MmapColumnStore,
    rows: std::ops::Range<usize>,
    metric: &ScaledMetric,
) -> Result<Option<ScaledRows>, BpannError> {
    let nr = rows.len();
    let d = train_x.ncols;
    let mut x = vec![0.0f64; nr * d];
    let mut norms = vec![0.0f64; nr];
    for (off, row) in rows.enumerate() {
        let rx = train_x.mmap_row_slice(row)?;
        let norm = fill_scaled(&mut x[off * d..(off + 1) * d], rx, metric);
        if !norm.is_finite() {
            return Ok(None);
        }
        norms[off] = norm;
    }
    Ok(Some(ScaledRows { x, norms }))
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

fn kth_smallest(vals: impl Iterator<Item = f64>, k: usize, buf: &mut Vec<f64>) -> f64 {
    buf.clear();
    buf.resize(k, f64::INFINITY);
    for v in vals {
        if v < buf[k - 1] {
            let pos = buf.partition_point(|&b| b <= v);
            buf.copy_within(pos..k - 1, pos + 1);
            buf[pos] = v;
        }
    }
    buf[k - 1]
}

fn score_gram_row(
    q_slice: &[f64],
    (gram_row, nx, nq_t, eps): (&[f64], &[f64], f64, f64),
    (ubs, top): (&mut Vec<f64>, &mut TopK),
    offer_row: &mut impl FnMut(usize, &[f64], &mut TopK) -> Result<(), BpannError>,
) -> Result<(), BpannError> {
    let mut cutoff = top.limit();
    if top.k > 0 && gram_row.len() >= top.k {
        let step = (gram_row.len() / KTH_SAMPLE_ROWS.max(16 * top.k)).max(1);
        let ub = gram_row.iter().zip(nx).step_by(step).map(|(&g, &n)| {
            let sum_n = nq_t + n;
            (sum_n - 2.0 * g) + eps * sum_n
        });
        cutoff = cutoff.min(kth_smallest(ub, top.k, ubs));
    }
    for (off, &g) in gram_row.iter().enumerate() {
        let sum_n = nq_t + nx[off];
        let lb = (sum_n - 2.0 * g) - eps * sum_n;
        if lb > cutoff {
            continue;
        }
        offer_row(off, q_slice, top)?;
        cutoff = cutoff.min(top.limit());
    }
    Ok(())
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
    let q_block = gram_q_block(nr);
    let mut qs = vec![0.0f64; q_block * d];
    let mut nq = vec![0.0f64; q_block];
    let mut gram = vec![0.0f64; q_block * nr];
    let mut ubs = Vec::new();
    let xt = (d <= COLS_MAX_DIM).then(|| transpose(&scaled.x, nr, d));
    for q0 in (0..queries.nrows()).step_by(q_block) {
        let qn = (queries.nrows() - q0).min(q_block);
        let mut finite = true;
        for (t, norm_slot) in nq.iter_mut().enumerate().take(qn) {
            let q_slice = copy_query_row(queries.row(q0 + t), &mut q_row);
            *norm_slot = fill_scaled(&mut qs[t * d..(t + 1) * d], q_slice, metric);
            finite &= norm_slot.is_finite();
        }
        if !finite {
            for t in 0..qn {
                let q_slice = copy_query_row(queries.row(q0 + t), &mut q_row);
                fallback(q_slice, &mut tops[q0 + t])?;
            }
            continue;
        }
        match &xt {
            Some(xt) => gram_cols(&qs[..qn * d], xt, (qn, nr, d), &mut gram[..qn * nr]),
            None => gram_nt(&qs[..qn * d], &scaled.x, (qn, nr, d), &mut gram[..qn * nr]),
        }
        for (t, &nq_t) in nq.iter().enumerate().take(qn) {
            let q_slice = copy_query_row(queries.row(q0 + t), &mut q_row);
            let args = (&gram[t * nr..(t + 1) * nr], scaled.norms.as_slice(), nq_t, eps);
            score_gram_row(q_slice, args, (&mut ubs, &mut tops[q0 + t]), &mut offer_row)?;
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
            batch_matches_scalar_scan_at_dim(d);
        }
    }

    fn batch_matches_scalar_scan_at_dim(d: usize) {
        let (n, nq, k) = (128, 32, 10);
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
