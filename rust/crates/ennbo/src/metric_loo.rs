use ndarray::{ArrayView2, Axis};

use crate::metric_probe::probe_rows;
use crate::metric_weights::variance_or_unit;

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
    let order = |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1));
    let mut dist = Vec::with_capacity(n - 1);
    let block = (GRAM_BLOCK_ENTRIES / n).max(1);
    for (b, rows) in probes.chunks(block).enumerate() {
        let gram = az.select(Axis(0), rows).dot(&zt);
        for (q, &i) in rows.iter().enumerate() {
            dist.clear();
            let row_i = row_a[i];
            for r in 0..n {
                if r == i {
                    continue;
                }
                dist.push((row_i + row_a[r] - 2.0 * gram[[q, r]], r));
            }
            dist.select_nth_unstable_by(k - 1, order);
            dist[..k].sort_by(order);
            let at = (b * block + q) * k;
            for t in 0..k {
                nbr[at + t] = dist[t].1;
                d2n[at + t] = dist[t].0;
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
    let mut mean = vec![0.0; d];
    let mut spr = vec![1.0; d];
    for j in 0..d {
        let col: Vec<f64> = (0..n).map(|i| x[i * d + j]).collect();
        mean[j] = col.iter().sum::<f64>() / n as f64;
        spr[j] = variance_or_unit(col.iter().copied());
    }
    let mut z = vec![0.0; n * d];
    for i in 0..n {
        for j in 0..d {
            z[i * d + j] = (x[i * d + j] - mean[j]) / spr[j].sqrt();
        }
    }
    let a_scaled: Vec<f64> = (0..d).map(|j| a[j] * spr[j]).collect();
    let probes = probe_rows(n);
    let (nbr, d2n) = loo_neighbors(&z, &a_scaled, n, d, kk, &probes);
    let mut columns = Vec::with_capacity(m);
    for col in 0..m {
        let raw: Vec<f64> = (0..n).map(|i| y[i * m + col]).collect();
        let yvar = variance_or_unit(raw.iter().copied());
        let ymean = raw.iter().sum::<f64>() / n as f64;
        let yz: Vec<f64> = raw.iter().map(|v| (v - ymean) / yvar.sqrt()).collect();
        columns.push(yz);
    }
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
        let mut dist: Vec<(f64, usize)> = (0..50).map(|i| ((i * 17 % 50) as f64, i)).collect();
        dist.push((3.0, 3));
        let k = 10;
        let order = |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1));
        let mut full = dist.clone();
        full.sort_by(order);
        let mut part = dist;
        part.select_nth_unstable_by(k - 1, order);
        part[..k].sort_by(order);
        assert_eq!(&full[..k], &part[..k]);
    }
}
