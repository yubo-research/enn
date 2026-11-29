const EPS: f64 = 1e-9;
const MIN_VAR: f64 = 1e-24;
const SCALE_GRID: [f64; 13] = [
    0.01,
    0.031_622_776_601_683_79,
    0.1,
    0.316_227_766_016_837_94,
    1.0,
    3.162_277_660_168_379_5,
    10.0,
    31.622_776_601_683_793,
    100.0,
    316.227_766_016_837_96,
    1000.0,
    3_162.277_660_168_379_5,
    10_000.0,
];
const NOISE_GRID: [f64; 7] = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0];

fn variance(col: &[f64]) -> f64 {
    let n = col.len() as f64;
    let mean = col.iter().sum::<f64>() / n;
    let var = col.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    if var > MIN_VAR {
        var
    } else {
        1.0
    }
}

pub const LOO_QUERIES: usize = 1000;

pub fn loo_query_rows(n: usize) -> Vec<usize> {
    if n <= LOO_QUERIES {
        return (0..n).collect();
    }
    (0..LOO_QUERIES).map(|t| t * n / LOO_QUERIES).collect()
}

fn push_top_k(best: &mut Vec<(f64, usize)>, cand: (f64, usize), k: usize) {
    let before =
        |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).is_lt();
    if best.len() == k && !before(&cand, &best[k - 1]) {
        return;
    }
    let at = best.partition_point(|p| before(p, &cand));
    if best.len() == k {
        best.pop();
    }
    best.insert(at, cand);
}

fn loo_neighbors(
    z: &[f64],
    a_scaled: &[f64],
    n: usize,
    d: usize,
    k: usize,
    queries: &[usize],
) -> (Vec<usize>, Vec<f64>) {
    let q = queries.len();
    let mut nbr = vec![0usize; q * k];
    let mut d2n = vec![0.0; q * k];
    if k == 0 {
        return (nbr, d2n);
    }
    let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
    for (t, &i) in queries.iter().enumerate() {
        best.clear();
        let zi = &z[i * d..(i + 1) * d];
        for r in 0..n {
            if r == i {
                continue;
            }
            let zr = &z[r * d..(r + 1) * d];
            let mut s = 0.0;
            for j in 0..d {
                let dz = zi[j] - zr[j];
                s += a_scaled[j] * dz * dz;
            }
            if best.len() < k || s <= best[k - 1].0 {
                push_top_k(&mut best, (s, r), k);
            }
        }
        for (u, &(dist, r)) in best.iter().enumerate() {
            nbr[t * k + u] = r;
            d2n[t * k + u] = dist;
        }
    }
    (nbr, d2n)
}

fn row_loglik(columns: &[Vec<f64>], nbr: &[usize], d2n: &[f64], k: usize, at: (usize, usize), hyper: (f64, f64)) -> Vec<f64> {
    let (t, i) = at;
    let (scale, noise) = hyper;
    let mut wsum = 0.0;
    let mut wysums = vec![0.0; columns.len()];
    for u in 0..k {
        let w = 1.0 / (EPS + (d2n[t * k + u] * scale).max(0.0) + noise);
        wsum += w;
        for (sum, column) in wysums.iter_mut().zip(columns) {
            *sum += w * column[nbr[t * k + u]];
        }
    }
    let var = 1.0 / wsum + noise;
    let norm = -0.5 * (2.0 * std::f64::consts::PI * var).ln();
    wysums
        .iter()
        .zip(columns)
        .map(|(&wy, column)| {
            let err = column[i] - wy / wsum;
            norm - 0.5 * err * err / var
        })
        .collect()
}

fn joint_loglik(
    columns: &[Vec<f64>],
    nbr: &[usize],
    d2n: &[f64],
    queries: &[usize],
    k: usize,
) -> (f64, Vec<f64>) {
    let n = queries.len();
    let m = columns.len();
    let mut best = vec![f64::NEG_INFINITY; m];
    let mut best_hyper = vec![(SCALE_GRID[0], NOISE_GRID[0]); m];
    let mut sums = vec![0.0; m];
    for &scale in &SCALE_GRID {
        for &noise in &NOISE_GRID {
            sums.fill(0.0);
            for (t, &i) in queries.iter().enumerate() {
                let row = row_loglik(columns, nbr, d2n, k, (t, i), (scale, noise));
                for (sum, v) in sums.iter_mut().zip(row) {
                    *sum += v;
                }
            }
            for ((best, hyper), sum) in best.iter_mut().zip(best_hyper.iter_mut()).zip(&sums) {
                if sum / n as f64 > *best {
                    *best = sum / n as f64;
                    *hyper = (scale, noise);
                }
            }
        }
    }
    let rows = queries
        .iter()
        .enumerate()
        .map(|(t, &i)| {
            (0..m)
                .map(|c| row_loglik(&columns[c..=c], nbr, d2n, k, (t, i), best_hyper[c])[0])
                .sum::<f64>()
                / m as f64
        })
        .collect();
    (best.iter().sum::<f64>() / m as f64, rows)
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
    let mut mean = vec![0.0; d];
    let mut spr = vec![1.0; d];
    for j in 0..d {
        let col: Vec<f64> = (0..n).map(|i| x[i * d + j]).collect();
        mean[j] = col.iter().sum::<f64>() / n as f64;
        spr[j] = variance(&col);
    }
    let mut z = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d {
            z[i * d + j] = (x[i * d + j] - mean[j]) / spr[j].sqrt();
        }
    }
    let a_scaled: Vec<f64> = (0..d).map(|j| a[j] * spr[j]).collect();
    let queries = loo_query_rows(n);
    let (nbr, d2n) = loo_neighbors(&z, &a_scaled, n, d, kk, &queries);
    let mut columns = Vec::with_capacity(m);
    for col in 0..m {
        let raw: Vec<f64> = (0..n).map(|i| y[i * m + col]).collect();
        let yvar = variance(&raw);
        let ymean = raw.iter().sum::<f64>() / n as f64;
        let yz: Vec<f64> = raw.iter().map(|v| (v - ymean) / yvar.sqrt()).collect();
        columns.push(yz);
    }
    joint_loglik(&columns, &nbr, &d2n, &queries, kk)
}

#[cfg(test)]
mod tests {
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
    fn row_logliks_average_to_the_score() {
        let (n, d, m) = (60, 3, 2);
        let x: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.37).sin()).collect();
        let y: Vec<f64> = (0..n * m).map(|i| (i as f64 * 0.11).cos()).collect();
        let (score, rows) = super::loo_loglik_rows(&x, n, d, &y, m, &[1.0, 2.0, 0.5], 10);
        assert_eq!(rows.len(), n);
        let mean = rows.iter().sum::<f64>() / n as f64;
        assert!((mean - score).abs() < 1e-12);
    }
}
