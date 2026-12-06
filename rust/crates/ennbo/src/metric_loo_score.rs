const EPS: f64 = 1e-9;
const LN_CHUNK: usize = 16;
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
const NOISES: usize = NOISE_GRID.len();

struct LooData<'a> {
    columns: &'a [Vec<f64>],
    nbr: &'a [usize],
    d2n: &'a [f64],
    k: usize,
}

fn add_row_loglik(
    data: &LooData<'_>,
    at: (usize, usize),
    hyper: (f64, f64),
    wysums: &mut [f64],
    out: &mut [f64],
) {
    let (t, i) = at;
    let (scale, noise) = hyper;
    let mut wsum = 0.0;
    wysums.fill(0.0);
    let base = t * data.k;
    for u in 0..data.k {
        let w = 1.0 / (EPS + (data.d2n[base + u] * scale).max(0.0) + noise);
        wsum += w;
        let nb = data.nbr[base + u];
        for (sum, column) in wysums.iter_mut().zip(data.columns) {
            *sum += w * column[nb];
        }
    }
    let var = 1.0 / wsum + noise;
    let norm = -0.5 * (2.0 * std::f64::consts::PI * var).ln();
    let inv_wsum = 1.0 / wsum;
    let half_inv_var = 0.5 / var;
    for ((dst, &wy), column) in out.iter_mut().zip(wysums.iter()).zip(data.columns) {
        let err = column[i] - wy * inv_wsum;
        *dst += norm - half_inv_var * err * err;
    }
}

struct GatheredLoo {
    q: usize,
    m: usize,
    k: usize,
    target: Vec<f64>,
    near: Vec<f64>,
}

impl GatheredLoo {
    fn new(columns: &[Vec<f64>], nbr: &[usize], queries: &[usize], k: usize) -> Self {
        let (q, m) = (queries.len(), columns.len());
        let mut target = vec![0.0; q * m];
        let mut near = vec![0.0; q * m * k];
        for (t, &i) in queries.iter().enumerate() {
            for (c, column) in columns.iter().enumerate() {
                target[t * m + c] = column[i];
                for u in 0..k {
                    near[(t * m + c) * k + u] = column[nbr[t * k + u]];
                }
            }
        }
        Self { q, m, k, target, near }
    }

    fn add_scale(&self, d2n: &[f64], scale: f64, sums: &mut [[f64; NOISES]]) {
        let (m, k) = (self.m, self.k);
        let mut ln_var = [0.0; NOISES];
        let mut var_prod = [1.0; NOISES];
        let mut wy = vec![[0.0; NOISES]; m];
        for t in 0..self.q {
            let mut wsum = [0.0; NOISES];
            wy.iter_mut().for_each(|a| *a = [0.0; NOISES]);
            for (u, &dist) in d2n[t * k..(t + 1) * k].iter().enumerate() {
                let ds = EPS + (dist * scale).max(0.0);
                let mut w = [0.0; NOISES];
                for j in 0..NOISES {
                    w[j] = 1.0 / (ds + NOISE_GRID[j]);
                    wsum[j] += w[j];
                }
                for (c, acc) in wy.iter_mut().enumerate() {
                    let yv = self.near[(t * m + c) * k + u];
                    for j in 0..NOISES {
                        acc[j] += w[j] * yv;
                    }
                }
            }
            let mut half_inv_var = [0.0; NOISES];
            let mut inv_wsum = [0.0; NOISES];
            for j in 0..NOISES {
                let var = 1.0 / wsum[j] + NOISE_GRID[j];
                var_prod[j] *= var;
                half_inv_var[j] = 0.5 / var;
                inv_wsum[j] = 1.0 / wsum[j];
            }
            if (t + 1) % LN_CHUNK == 0 {
                for j in 0..NOISES {
                    ln_var[j] += var_prod[j].ln();
                    var_prod[j] = 1.0;
                }
            }
            for (c, sum) in sums.iter_mut().enumerate() {
                let target = self.target[t * m + c];
                for j in 0..NOISES {
                    let err = target - wy[c][j] * inv_wsum[j];
                    sum[j] -= half_inv_var[j] * err * err;
                }
            }
        }
        let ln_two_pi = (2.0 * std::f64::consts::PI).ln();
        for j in 0..NOISES {
            ln_var[j] += var_prod[j].ln();
            let norm_total = -0.5 * (self.q as f64 * ln_two_pi + ln_var[j]);
            for sum in sums.iter_mut() {
                sum[j] += norm_total;
            }
        }
    }
}


pub(crate) fn joint_loglik(
    columns: &[Vec<f64>],
    nbr: &[usize],
    d2n: &[f64],
    queries: &[usize],
    k: usize,
) -> (f64, Vec<f64>) {
    let n = queries.len();
    let m = columns.len();
    let gathered = GatheredLoo::new(columns, nbr, queries, k);
    let mut best = vec![f64::NEG_INFINITY; m];
    let mut best_hyper = vec![(SCALE_GRID[0], NOISE_GRID[0]); m];
    let mut sums = vec![[0.0; NOISES]; m];
    for &scale in &SCALE_GRID {
        sums.iter_mut().for_each(|a| *a = [0.0; NOISES]);
        gathered.add_scale(d2n, scale, &mut sums);
        for (j, &noise) in NOISE_GRID.iter().enumerate() {
            for ((best, hyper), sum) in best.iter_mut().zip(best_hyper.iter_mut()).zip(&sums) {
                if sum[j] / n as f64 > *best {
                    *best = sum[j] / n as f64;
                    *hyper = (scale, noise);
                }
            }
        }
    }
    let data = LooData { columns, nbr, d2n, k };
    let mut single_wy = [0.0; 1];
    let mut single_out = [0.0; 1];
    let rows = queries
        .iter()
        .enumerate()
        .map(|(t, &i)| {
            let mut acc = 0.0;
            for (c, &hyper) in best_hyper.iter().enumerate() {
                single_out[0] = 0.0;
                let single = LooData { columns: &data.columns[c..=c], nbr, d2n, k };
                add_row_loglik(&single, (t, i), hyper, &mut single_wy, &mut single_out);
                acc += single_out[0];
            }
            acc / m as f64
        })
        .collect();
    (best.iter().sum::<f64>() / m as f64, rows)
}
