use ndarray::{ArrayView2, Axis};

use crate::metric_probe::{by_distance_then_row, nearest_others, probe_rows};
use crate::metric_weights::{column, standardized, variance_or_unit};

const EPS: f64 = 1e-9;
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

const GRAM_BLOCK_ENTRIES: usize = 1 << 20;

fn loo_neighbors(
    z: &[f64],
    a_scaled: &[f64],
    n: usize,
    d: usize,
    k: usize,
    probes: &[usize],
) -> (Vec<usize>, Vec<f64>) {
    let mut row_a = vec![0.0; n];
    let mut az = vec![0.0; n * d];
    for r in 0..n {
        let mut s = 0.0;
        for j in 0..d {
            let zj = z[r * d + j];
            let azj = a_scaled[j] * zj;
            az[r * d + j] = azj;
            s += azj * zj;
        }
        row_a[r] = s;
    }
    let mut nbr = vec![0usize; probes.len() * k];
    let mut d2n = vec![0.0; probes.len() * k];
    if k == 0 {
        return (nbr, d2n);
    }
    let az = ArrayView2::from_shape((n, d), az.as_slice()).expect("az is n by d");
    let zv = ArrayView2::from_shape((n, d), z).expect("z is n by d");
    let zt = zv.t();
    let mut dist = Vec::with_capacity(n - 1);
    let block = (GRAM_BLOCK_ENTRIES / n).max(1);
    for (b, rows) in probes.chunks(block).enumerate() {
        let gram = az.select(Axis(0), rows).dot(&zt);
        for (q, &i) in rows.iter().enumerate() {
            let row_i = row_a[i];
            let near = nearest_others(n, |r| row_i + row_a[r] - 2.0 * gram[[q, r]], i, k, &mut dist);
            near.sort_by(by_distance_then_row);
            let at = (b * block + q) * k;
            for (t, &(d2, r)) in near.iter().enumerate() {
                nbr[at + t] = r;
                d2n[at + t] = d2;
            }
        }
    }
    (nbr, d2n)
}

fn joint_loglik(
    columns: &[Vec<f64>],
    nbr: &[usize],
    d2n: &[f64],
    probes: &[usize],
    k: usize,
) -> f64 {
    let m = columns.len();
    let mut best = vec![f64::NEG_INFINITY; m];
    let mut sums = vec![0.0; m];
    let mut wysums = vec![0.0; m];
    for &scale in &SCALE_GRID {
        for &noise in &NOISE_GRID {
            sums.fill(0.0);
            for (q, &i) in probes.iter().enumerate() {
                let mut wsum = 0.0;
                wysums.fill(0.0);
                for t in 0..k {
                    let w = 1.0 / (EPS + (d2n[q * k + t] * scale).max(0.0) + noise);
                    wsum += w;
                    for (sum, column) in wysums.iter_mut().zip(columns) {
                        *sum += w * column[nbr[q * k + t]];
                    }
                }
                let var = 1.0 / wsum + noise;
                let norm = -0.5 * (2.0 * std::f64::consts::PI * var).ln();
                for ((sum, &wy), column) in sums.iter_mut().zip(&wysums).zip(columns) {
                    let err = column[i] - wy / wsum;
                    *sum += norm - 0.5 * err * err / var;
                }
            }
            for (best, sum) in best.iter_mut().zip(&sums) {
                *best = best.max(sum / probes.len() as f64);
            }
        }
    }
    best.iter().sum::<f64>() / m as f64
}

pub fn loo_loglik(x: &[f64], n: usize, d: usize, y: &[f64], m: usize, a: &[f64], k: usize) -> f64 {
    let kk = k.min(n - 1);
    let x_cols: Vec<Vec<f64>> = (0..d).map(|j| column(x, n, d, j)).collect();
    let a_scaled: Vec<f64> = x_cols
        .iter()
        .zip(a)
        .map(|(c, aj)| aj * variance_or_unit(c.iter().copied()))
        .collect();
    let z_cols: Vec<Vec<f64>> = x_cols.iter().map(|c| standardized(c)).collect();
    let z: Vec<f64> = (0..n * d).map(|t| z_cols[t % d][t / d]).collect();
    let probes = probe_rows(n);
    let (nbr, d2n) = loo_neighbors(&z, &a_scaled, n, d, kk, &probes);
    let columns: Vec<Vec<f64>> = (0..m).map(|c| standardized(&column(y, n, m, c))).collect();
    joint_loglik(&columns, &nbr, &d2n, &probes, kk)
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
    fn partial_select_matches_full_sort_top_k() {
        use crate::metric_probe::{by_distance_then_row, nearest_others};
        let mut dists: Vec<f64> = (0..50).map(|i| (i * 17 % 50) as f64).collect();
        dists[7] = 3.0;
        let (i, k) = (5, 10);
        let mut full: Vec<(f64, usize)> = dists
            .iter()
            .enumerate()
            .filter(|&(r, _)| r != i)
            .map(|(r, &v)| (v, r))
            .collect();
        full.sort_by(by_distance_then_row);
        let mut buf = Vec::new();
        let part = nearest_others(dists.len(), |r| dists[r], i, k, &mut buf);
        part.sort_by(by_distance_then_row);
        assert_eq!(&full[..k], part);
    }
}
