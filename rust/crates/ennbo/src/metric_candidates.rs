use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::metric_sobol::DEPENDENCE_Z;
use crate::metric_weights::{column, variance_or_unit, weight_units, weights_from_units};

pub const RIDGE_ALPHA: f64 = 0.05;
pub const RIDGE_FLOOR: f64 = 0.05;
pub const PERMUTATION_FLOOR: f64 = 1e-6;
pub const PERMUTATION_SEED: u64 = 0;
const MIN_PIVOT: f64 = 1e-12;

fn standardized(values: &[f64]) -> Vec<f64> {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let sd = variance_or_unit(values.iter().copied()).sqrt();
    values.iter().map(|v| (v - mean) / sd).collect()
}

fn cholesky(a: &[f64], d: usize) -> Vec<f64> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|t| l[i * d + t] * l[j * d + t]).sum();
            let v = a[i * d + j] - dot;
            l[i * d + j] = if i == j {
                v.max(MIN_PIVOT).sqrt()
            } else {
                v / l[j * d + j]
            };
        }
    }
    l
}

fn cholesky_solve(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut z = vec![0.0; d];
    for i in 0..d {
        let dot: f64 = (0..i).map(|t| l[i * d + t] * z[t]).sum();
        z[i] = (b[i] - dot) / l[i * d + i];
    }
    let mut beta = vec![0.0; d];
    for i in (0..d).rev() {
        let dot: f64 = (i + 1..d).map(|t| l[t * d + i] * beta[t]).sum();
        beta[i] = (z[i] - dot) / l[i * d + i];
    }
    beta
}

fn chi_square_cutoff(q: usize) -> f64 {
    let q = q as f64;
    let c = 2.0 / (9.0 * q);
    q * (1.0 - c + DEPENDENCE_Z * c.sqrt()).powi(3)
}

fn inverse_diagonal(l: &[f64], d: usize) -> Vec<f64> {
    (0..d)
        .map(|j| {
            let mut e = vec![0.0; d];
            e[j] = 1.0;
            cholesky_solve(l, &e, d)[j]
        })
        .collect()
}

fn gram_matrix(cols: &[Vec<f64>], d: usize) -> Vec<f64> {
    let mut gram = vec![0.0; d * d];
    for a in 0..d {
        for b in 0..=a {
            let v: f64 = cols[a].iter().zip(&cols[b]).map(|(p, q)| p * q).sum();
            gram[a * d + b] = v;
            gram[b * d + a] = v;
        }
        gram[a * d + a] += RIDGE_ALPHA;
    }
    gram
}

fn residual_variance(cols: &[Vec<f64>], yz: &[f64], beta: &[f64], n: usize) -> f64 {
    let dof = n.saturating_sub(cols.len() + 1).max(1) as f64;
    let sse: f64 = (0..n)
        .map(|i| {
            let fit: f64 = cols.iter().zip(beta).map(|(c, b)| c[i] * b).sum();
            (yz[i] - fit).powi(2)
        })
        .sum();
    sse / dof
}

fn ridge_importance(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    members: &[Vec<usize>],
) -> Vec<f64> {
    let cols: Vec<Vec<f64>> = (0..d).map(|j| standardized(&column(x, n, d, j))).collect();
    let l = cholesky(&gram_matrix(&cols, d), d);
    let inv = inverse_diagonal(&l, d);
    let mut s = vec![0.0; members.len()];
    for out in 0..m {
        let yz = standardized(&column(y, n, m, out));
        let rhs: Vec<f64> = cols
            .iter()
            .map(|c| c.iter().zip(&yz).map(|(p, q)| p * q).sum())
            .collect();
        let beta = cholesky_solve(&l, &rhs, d);
        let sigma2 = residual_variance(&cols, &yz, &beta, n).max(MIN_PIVOT);
        for (acc, g) in s.iter_mut().zip(members) {
            let wald: f64 = g
                .iter()
                .map(|&j| beta[j] * beta[j] / (sigma2 * inv[j]))
                .sum();
            if wald > chi_square_cutoff(g.len()) {
                *acc += g.iter().map(|&j| beta[j] * beta[j]).sum::<f64>().sqrt() / m as f64;
            }
        }
    }
    s
}

pub fn ridge_weights(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    tied: &[Vec<usize>],
) -> Vec<f64> {
    let (members, unit) = weight_units(d, tied);
    let s = ridge_importance(x, n, d, y, m, &members);
    weights_from_units(s, &unit, x, n, d, tied, RIDGE_FLOOR)
}

fn pair_distances(x: &[f64], n: usize, d: usize, base: &[f64]) -> Vec<f64> {
    let mut dd = vec![0.0; n * n];
    for i in 0..n {
        for r in 0..n {
            dd[i * n + r] = (0..d)
                .map(|j| base[j] * (x[i * d + j] - x[r * d + j]).powi(2))
                .sum();
        }
    }
    dd
}

fn knn_row_errors(dd: &[f64], targets: &[Vec<f64>], n: usize, k: usize) -> Vec<f64> {
    let mut dist: Vec<(f64, usize)> = Vec::with_capacity(n);
    let order = |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1));
    (0..n)
        .map(|i| {
            dist.clear();
            dist.extend((0..n).filter(|&r| r != i).map(|r| (dd[i * n + r], r)));
            dist.select_nth_unstable_by(k - 1, order);
            targets
                .iter()
                .map(|t| {
                    let pred = dist[..k].iter().map(|&(_, r)| t[r]).sum::<f64>() / k as f64;
                    (t[i] - pred).powi(2)
                })
                .sum::<f64>()
                / targets.len() as f64
        })
        .collect()
}

fn significant_increase(permuted: &[f64], reference: &[f64]) -> f64 {
    let n = reference.len() as f64;
    let diff: Vec<f64> = permuted.iter().zip(reference).map(|(p, r)| p - r).collect();
    let mean = diff.iter().sum::<f64>() / n;
    let var = diff.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    if mean > DEPENDENCE_Z * (var / n).sqrt() {
        mean
    } else {
        0.0
    }
}

fn permute_distances(
    dp: &mut [f64],
    x: &[f64],
    n: usize,
    d: usize,
    base: &[f64],
    group: &[usize],
    p: &[usize],
) {
    for &j in group {
        for i in 0..n {
            for r in 0..n {
                let old = (x[i * d + j] - x[r * d + j]).powi(2);
                let new = (x[p[i] * d + j] - x[p[r] * d + j]).powi(2);
                dp[i * n + r] += base[j] * (new - old);
            }
        }
    }
}

pub struct PermutationInput<'a> {
    pub x: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub y: &'a [f64],
    pub m: usize,
    pub tied: &'a [Vec<usize>],
    pub base: &'a [f64],
    pub k: usize,
}

pub fn permutation_weights(input: &PermutationInput<'_>) -> Vec<f64> {
    let PermutationInput {
        x,
        n,
        d,
        y,
        m,
        tied,
        base,
        k,
    } = *input;
    let k = k.clamp(1, n - 1);
    let (members, unit) = weight_units(d, tied);
    let targets: Vec<Vec<f64>> = (0..m).map(|j| standardized(&column(y, n, m, j))).collect();
    let dd = pair_distances(x, n, d, base);
    let reference = knn_row_errors(&dd, &targets, n, k);
    let mut rng = StdRng::seed_from_u64(PERMUTATION_SEED);
    let mut p: Vec<usize> = (0..n).collect();
    let orders: Vec<Vec<usize>> = members
        .iter()
        .map(|_| {
            p.shuffle(&mut rng);
            p.clone()
        })
        .collect();
    let s: Vec<f64> = members
        .par_iter()
        .zip(orders.par_iter())
        .map_init(
            || dd.clone(),
            |dp, (g, p)| {
                dp.copy_from_slice(&dd);
                permute_distances(dp, x, n, d, base, g, p);
                significant_increase(&knn_row_errors(dp, &targets, n, k), &reference)
            },
        )
        .collect();
    weights_from_units(s, &unit, x, n, d, tied, PERMUTATION_FLOOR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solve_recovers_a_known_solution() {
        let a = [4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let want = [1.0, -2.0, 0.5];
        let b: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| a[i * 3 + j] * want[j]).sum())
            .collect();
        let got = cholesky_solve(&cholesky(&a, 3), &b, 3);
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-12, "{got:?}");
        }
    }

    #[test]
    fn knn_row_errors_exclude_the_row_itself() {
        let n = 4;
        let dd = vec![0.0; n * n];
        let targets = vec![vec![1.0, 1.0, 1.0, 5.0]];
        let got = knn_row_errors(&dd, &targets, n, 3);
        let near = (1.0_f64 - 7.0 / 3.0).powi(2);
        assert_eq!(got.len(), n);
        for (g, w) in got.iter().zip([near, near, near, 16.0]) {
            assert!((g - w).abs() < 1e-12, "{got:?}");
        }
    }

    #[test]
    fn increase_must_clear_three_standard_errors() {
        let reference = vec![1.0; 100];
        let steady: Vec<f64> = (0..100).map(|i| 1.1 + 0.01 * (i % 2) as f64).collect();
        assert!((significant_increase(&steady, &reference) - 0.105).abs() < 1e-12);
        let noisy: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 2.1 } else { 0.1 })
            .collect();
        assert_eq!(significant_increase(&noisy, &reference), 0.0);
    }

    #[test]
    fn chi_square_cutoff_is_near_the_three_sigma_quantile() {
        for (q, exact) in [(1, 10.273), (4, 17.801), (16, 38.347)] {
            let got = chi_square_cutoff(q);
            assert!((got / exact - 1.0).abs() < 0.03, "q {q}: {got} vs {exact}");
        }
    }
}
