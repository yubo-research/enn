use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::metric_probe::probe_rows;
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

fn row_distances(x: &[f64], n: usize, d: usize, base: &[f64], i: usize, out: &mut [f64]) {
    for (r, o) in out.iter_mut().enumerate().take(n) {
        *o = (0..d)
            .map(|j| base[j] * (x[i * d + j] - x[r * d + j]).powi(2))
            .sum();
    }
}

fn knn_row_error(
    row: &[f64],
    i: usize,
    targets: &[Vec<f64>],
    k: usize,
    dist: &mut Vec<(f64, usize)>,
) -> f64 {
    let order = |p: &(f64, usize), q: &(f64, usize)| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1));
    dist.clear();
    dist.extend(
        row.iter()
            .enumerate()
            .filter(|&(r, _)| r != i)
            .map(|(r, &v)| (v, r)),
    );
    dist.select_nth_unstable_by(k - 1, order);
    targets
        .iter()
        .map(|t| {
            let pred = dist[..k].iter().map(|&(_, r)| t[r]).sum::<f64>() / k as f64;
            (t[i] - pred).powi(2)
        })
        .sum::<f64>()
        / targets.len() as f64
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

struct Permuted<'a> {
    x: &'a [f64],
    d: usize,
    base: &'a [f64],
    group: &'a [usize],
    p: &'a [usize],
}

impl Permuted<'_> {
    fn shift_row(&self, row: &mut [f64], i: usize) {
        let Self {
            x,
            d,
            base,
            group,
            p,
        } = *self;
        for &j in group {
            for (r, v) in row.iter_mut().enumerate() {
                let old = (x[i * d + j] - x[r * d + j]).powi(2);
                let new = (x[p[i] * d + j] - x[p[r] * d + j]).powi(2);
                *v += base[j] * (new - old);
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
    let mut rng = StdRng::seed_from_u64(PERMUTATION_SEED);
    let mut p: Vec<usize> = (0..n).collect();
    let orders: Vec<Vec<usize>> = members
        .iter()
        .map(|_| {
            p.shuffle(&mut rng);
            p.clone()
        })
        .collect();
    let shuffles: Vec<Permuted<'_>> = members
        .iter()
        .zip(&orders)
        .map(|(group, p)| Permuted {
            x,
            d,
            base,
            group,
            p,
        })
        .collect();
    let per_probe: Vec<(f64, Vec<f64>)> = probe_rows(n)
        .par_iter()
        .map_init(
            || (vec![0.0; n], vec![0.0; n], Vec::with_capacity(n)),
            |(row, shifted, dist), &i| {
                row_distances(x, n, d, base, i, row);
                let reference = knn_row_error(row, i, &targets, k, dist);
                let errors = shuffles
                    .iter()
                    .map(|shuffle| {
                        shifted.copy_from_slice(row);
                        shuffle.shift_row(shifted, i);
                        knn_row_error(shifted, i, &targets, k, dist)
                    })
                    .collect();
                (reference, errors)
            },
        )
        .collect();
    let reference: Vec<f64> = per_probe.iter().map(|(r, _)| *r).collect();
    let s: Vec<f64> = (0..shuffles.len())
        .map(|g| {
            let permuted: Vec<f64> = per_probe.iter().map(|(_, e)| e[g]).collect();
            significant_increase(&permuted, &reference)
        })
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
    fn knn_row_error_excludes_the_row_itself() {
        let row = vec![0.0; 4];
        let targets = vec![vec![1.0, 1.0, 1.0, 5.0]];
        let mut dist = Vec::new();
        let got: Vec<f64> = (0..4)
            .map(|i| knn_row_error(&row, i, &targets, 3, &mut dist))
            .collect();
        let near = (1.0_f64 - 7.0 / 3.0).powi(2);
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
