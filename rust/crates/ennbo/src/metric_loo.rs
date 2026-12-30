use crate::metric_loo_kd::{loo_neighbors, push_top_k, valid_weights, KD_MAX_DIM};
use crate::metric_loo_score::joint_loglik;

const MIN_VAR: f64 = 1e-24;


pub const LOO_QUERIES: usize = 200;
pub const LOO_GATE_QUERIES: usize = 1000;

pub fn loo_query_rows(n: usize) -> Vec<usize> {
    spread_rows(n, LOO_QUERIES)
}

fn spread_rows(n: usize, q: usize) -> Vec<usize> {
    if n <= q {
        return (0..n).collect();
    }
    (0..q).map(|t| t * n / q).collect()
}

const GRAM_BLOCK_ROWS: usize = 2048;
const GRAM_BLOCK_BYTES: usize = 4 << 20;

fn scan_gram_slice(
    gram_row: &[f64],
    norms: &[f64],
    nq: f64,
    (start, q_row, k): (usize, usize, usize),
    range: std::ops::Range<usize>,
    best: &mut Vec<(f64, usize)>,
) {
    let mut limit = if best.len() == k { best[k - 1].0 } else { f64::INFINITY };
    for off in range {
        let r = start + off;
        if r == q_row {
            continue;
        }
        let s = (nq + norms[off] - 2.0 * gram_row[off]).max(0.0);
        if s <= limit {
            push_top_k(best, (s, r), k);
            if best.len() == k {
                limit = best[k - 1].0;
            }
        }
    }
}

pub(crate) fn gram_block_rows(num_dim: usize) -> usize {
    (GRAM_BLOCK_BYTES / (num_dim.max(1) * 8)).clamp(64, GRAM_BLOCK_ROWS)
}

fn standardize_row(src: &[f64], mean: &[f64], w: &[f64], dst: &mut [f64]) -> f64 {
    let mut s = 0.0;
    for ((o, &v), (&mu, &wj)) in dst.iter_mut().zip(src).zip(mean.iter().zip(w)) {
        let z = (v - mu) * wj;
        *o = z;
        s += z * z;
    }
    s
}

fn gram_neighbors(
    x: &[f64],
    mean: &[f64],
    a: &[f64],
    (n, d, k): (usize, usize, usize),
    queries: &[usize],
) -> (Vec<usize>, Vec<f64>) {
    use ndarray::{Array2, ArrayView2};
    let w: Vec<f64> = a.iter().map(|v| v.sqrt()).collect();
    let qn = queries.len();
    let mut q_buf = vec![0.0; qn * d];
    let mut q_norms = vec![0.0; qn];
    for (t, &row) in queries.iter().enumerate() {
        q_norms[t] = standardize_row(
            &x[row * d..(row + 1) * d],
            mean,
            &w,
            &mut q_buf[t * d..(t + 1) * d],
        );
    }
    let q = Array2::from_shape_vec((qn, d), q_buf).expect("q shape");
    let block_rows = gram_block_rows(d);
    let mut zs_buf = vec![0.0; block_rows * d];
    let mut norms = vec![0.0; block_rows];
    let mut bests: Vec<Vec<(f64, usize)>> = vec![Vec::with_capacity(k + 1); qn];
    for start in (0..n).step_by(block_rows) {
        let end = (start + block_rows).min(n);
        let len = end - start;
        for (off, (src, dst)) in x[start * d..end * d]
            .chunks_exact(d)
            .zip(zs_buf[..len * d].chunks_exact_mut(d))
            .enumerate()
        {
            norms[off] = standardize_row(src, mean, &w, dst);
        }
        let zs = ArrayView2::from_shape((len, d), &zs_buf[..len * d]).expect("zs view");
        let gram = q.dot(&zs.t());
        for (t, &q_row) in queries.iter().enumerate() {
            let row_slice = gram.row(t);
            let gram_row = row_slice.as_slice().expect("contiguous gram row");
            let best = &mut bests[t];
            let nq = q_norms[t];
            if q_row >= start && q_row < end {
                let rel = q_row - start;
                let lo = rel.saturating_sub(k);
                let hi = (rel + k + 1).min(len);
                scan_gram_slice(gram_row, &norms[..len], nq, (start, q_row, k), lo..hi, best);
                scan_gram_slice(gram_row, &norms[..len], nq, (start, q_row, k), 0..lo, best);
                scan_gram_slice(gram_row, &norms[..len], nq, (start, q_row, k), hi..len, best);
            } else {
                scan_gram_slice(gram_row, &norms[..len], nq, (start, q_row, k), 0..len, best);
            }
        }
    }
    let mut nbr = vec![0usize; qn * k];
    let mut d2n = vec![0.0; qn * k];
    for (t, best) in bests.iter().enumerate() {
        for (u, &(dist, r)) in best.iter().enumerate() {
            nbr[t * k + u] = r;
            d2n[t * k + u] = dist;
        }
    }
    (nbr, d2n)
}

fn column_moments(x: &[f64], n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0; d];
    for row in x.chunks_exact(d).take(n) {
        for (acc, v) in mean.iter_mut().zip(row) {
            *acc += v;
        }
    }
    for v in &mut mean {
        *v /= n as f64;
    }
    let mut var = vec![0.0; d];
    for row in x.chunks_exact(d).take(n) {
        for ((acc, v), mu) in var.iter_mut().zip(row).zip(&mean) {
            *acc += (v - mu) * (v - mu);
        }
    }
    for v in &mut var {
        *v /= n as f64;
        if *v <= MIN_VAR {
            *v = 1.0;
        }
    }
    (mean, var)
}

fn standardize_y(y: &[f64], n: usize, m: usize) -> Vec<Vec<f64>> {
    let mut columns = Vec::with_capacity(m);
    for col in 0..m {
        let raw: Vec<f64> = (0..n).map(|i| y[i * m + col]).collect();
        let yvar = crate::metric_weights::variance_or_unit(raw.iter().copied());
        let ymean = raw.iter().sum::<f64>() / n as f64;
        let inv_sd = 1.0 / yvar.sqrt();
        columns.push(raw.iter().map(|v| (v - ymean) * inv_sd).collect());
    }
    columns
}

fn eval_loo_with_prep(
    x: &[f64],
    (n, d, kk): (usize, usize, usize),
    (mean, spr): (&[f64], &[f64]),
    columns: &[Vec<f64>],
    queries: &[usize],
    a: &[f64],
) -> (f64, Vec<f64>) {
    let (nbr, d2n) = if d > KD_MAX_DIM && kk > 0 && valid_weights(a) {
        gram_neighbors(x, mean, a, (n, d, kk), queries)
    } else {
        let a_scaled: Vec<f64> = (0..d).map(|j| a[j] * spr[j]).collect();
        let inv_sd: Vec<f64> = spr.iter().map(|v| 1.0 / v.sqrt()).collect();
        let mut z = vec![0.0; n * d];
        for (src, dst) in x.chunks_exact(d).take(n).zip(z.chunks_exact_mut(d)) {
            for ((o, &v), (&mu, &isd)) in dst.iter_mut().zip(src).zip(mean.iter().zip(&inv_sd)) {
                *o = (v - mu) * isd;
            }
        }
        loo_neighbors(&z, &a_scaled, n, d, kk, queries)
    };
    joint_loglik(columns, &nbr, &d2n, queries, kk)
}

pub fn loo_loglik(x: &[f64], n: usize, d: usize, y: &[f64], m: usize, a: &[f64], k: usize) -> f64 {
    loo_loglik_rows(x, n, d, y, m, a, k).0
}

pub fn loo_loglik_rows(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    a: &[f64],
    k: usize,
) -> (f64, Vec<f64>) {
    let kk = k.min(n - 1);
    let (mean, spr) = column_moments(x, n, d);
    let queries = loo_query_rows(n);
    let columns = standardize_y(y, n, m);
    eval_loo_with_prep(x, (n, d, kk), (&mean, &spr), &columns, &queries, a)
}

pub(crate) fn loo_loglik_many(
    x: &[f64],
    (n, d): (usize, usize),
    y: &[f64],
    m: usize,
    metrics: &[&[f64]],
    k: usize,
) -> Vec<(f64, Vec<f64>)> {
    loo_loglik_many_on(x, (n, d, LOO_QUERIES), y, m, metrics, k)
}

pub(crate) fn loo_loglik_many_on(
    x: &[f64],
    (n, d, q): (usize, usize, usize),
    y: &[f64],
    m: usize,
    metrics: &[&[f64]],
    k: usize,
) -> Vec<(f64, Vec<f64>)> {
    let kk = k.min(n - 1);
    let (mean, spr) = column_moments(x, n, d);
    let queries = spread_rows(n, q);
    let columns = standardize_y(y, n, m);
    metrics
        .iter()
        .map(|a| eval_loo_with_prep(x, (n, d, kk), (&mean, &spr), &columns, &queries, a))
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn weighted_sq_dist_matches_the_plain_sum_for_any_length() {
        for d in [0usize, 1, 7, 8, 9, 100] {
            let u: Vec<f64> = (0..d).map(|j| (j as f64 * 0.37).sin()).collect();
            let v: Vec<f64> = (0..d).map(|j| (j as f64 * 0.11).cos()).collect();
            let a: Vec<f64> = (0..d).map(|j| 0.5 + (j % 5) as f64).collect();
            let plain: f64 = (0..d).map(|j| a[j] * (u[j] - v[j]) * (u[j] - v[j])).sum();
            let fast = crate::metric_loo_kd::weighted_sq_dist(&u, &v, &a);
            assert!((fast - plain).abs() <= 1e-12 * plain.max(1.0), "d={d}");
        }
    }

    #[test]
    fn shared_geometry_preserves_each_output_score() {
        let (n, d, m) = (30, 3, 3);
        let x: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.3).sin()).collect();
        let y: Vec<f64> = (0..n * m).map(|i| (i as f64 * 0.1).cos()).collect();
        let weights = [0.1, 1.0, 3.0];
        let joint = super::loo_loglik(&x, n, d, &y, m, &weights, 10);
        let separate: f64 = (0..m)
            .map(|j| {
                let column: Vec<f64> = (0..n).map(|i| y[i * m + j]).collect();
                super::loo_loglik(&x, n, d, &column, 1, &weights, 10)
            })
            .sum::<f64>()
            / m as f64;
        assert_eq!(joint, separate);
    }

    #[test]
    fn streaming_top_k_matches_full_sort() {
        let mut dist: Vec<(f64, usize)> = (0..50).map(|i| ((i * 17 % 50) as f64, i)).collect();
        dist.push((3.0, 51));
        dist.push((3.0, 2));
        let k = 10;
        let order = |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1));
        let mut full = dist.clone();
        full.sort_by(order);
        let mut best = Vec::new();
        for c in dist {
            super::push_top_k(&mut best, c, k);
        }
        assert_eq!(&full[..k], &best[..]);
    }

    #[test]
    fn query_rows_are_distinct_spread_and_bounded() {
        assert_eq!(super::loo_query_rows(7), (0..7).collect::<Vec<_>>());
        let n = 10 * super::LOO_QUERIES + 3;
        let q = super::loo_query_rows(n);
        assert_eq!(q.len(), super::LOO_QUERIES);
        assert!(q.windows(2).all(|w| w[0] < w[1]));
        assert!(*q.last().unwrap() < n && q[0] == 0);
    }

    #[test]
    fn neighbors_match_brute_force() {
        let (n, d, k) = (40, 3, 5);
        let z: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.731).sin()).collect();
        let a = [0.5, 2.0, 1.0];
        let queries = [0, 7, 39];
        let (nbr, d2n) = super::loo_neighbors(&z, &a, n, d, k, &queries);
        for (t, &i) in queries.iter().enumerate() {
            let mut all: Vec<(f64, usize)> = (0..n)
                .filter(|&r| r != i)
                .map(|r| {
                    (
                        (0..d)
                            .map(|j| a[j] * (z[i * d + j] - z[r * d + j]).powi(2))
                            .sum(),
                        r,
                    )
                })
                .collect();
            all.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            for u in 0..k {
                assert_eq!(nbr[t * k + u], all[u].1);
                assert!((d2n[t * k + u] - all[u].0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn kd_tree_neighbors_match_brute_force_above_threshold() {
        let (n, d, k) = (300, 6, 10);
        let z: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.618_033_988_7).sin()).collect();
        let a = [0.1, 2.5, 0.0, 1.0, 0.5, 3.0];
        let queries = [0, 17, 149, 299];
        let (nbr, d2n) = super::loo_neighbors(&z, &a, n, d, k, &queries);
        for (t, &i) in queries.iter().enumerate() {
            let mut all: Vec<(f64, usize)> = (0..n)
                .filter(|&r| r != i)
                .map(|r| {
                    (
                        (0..d)
                            .map(|j| a[j] * (z[i * d + j] - z[r * d + j]).powi(2))
                            .sum(),
                        r,
                    )
                })
                .collect();
            all.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            for u in 0..k {
                assert_eq!(nbr[t * k + u], all[u].1);
                assert!((d2n[t * k + u] - all[u].0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn row_logliks_average_to_the_score() {
        let (n, d, m) = (60, 3, 2);
        let x: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.37).sin()).collect();
        let y: Vec<f64> = (0..n * m).map(|i| (i as f64 * 0.11).cos()).collect();
        let (score, rows) = super::loo_loglik_rows(&x, n, d, &y, m, &[1.0, 2.0, 0.5], 10);
        assert_eq!(rows.len(), n);
        let mean = rows.iter().sum::<f64>() / n as f64;
        assert!((mean - score).abs() < 1e-12);
    }

    #[test]
    fn high_dim_gram_pair_matches_separate_calls_and_exact_neighbors() {
        let (n, d, m, k) = (90, 40, 2, 5);
        let mut x = vec![0.0; n * d];
        for i in 0..n {
            let decay = 0.96f64.powi(i as i32);
            for j in 0..d {
                x[i * d + j] = decay * ((i * 31 + j * 17) as f64 * 0.13).sin();
            }
        }
        let y: Vec<f64> = (0..n * m).map(|i| (i as f64 * 0.19).cos()).collect();
        let w: Vec<f64> = (0..d).map(|j| if j < 4 { 10.0 } else { 0.05 }).collect();
        let ones = vec![1.0; d];
        let many = super::loo_loglik_many(&x, (n, d), &y, m, &[&w, &ones], k);
        let ((s1, r1), (s2, r2)) = (&many[0], &many[1]);
        let (e1, er1) = super::loo_loglik_rows(&x, n, d, &y, m, &w, k);
        let (e2, er2) = super::loo_loglik_rows(&x, n, d, &y, m, &ones, k);
        assert!((s1 - e1).abs() < 1e-12 && (s2 - e2).abs() < 1e-12);
        assert_eq!(r1.len(), n);
        for (a, b) in r1.iter().zip(&er1).chain(r2.iter().zip(&er2)) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
