use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::RngExt;
use std::collections::HashMap;

use crate::error::ENNError;

type ScaledSe = (Array2<f64>, Array2<f64>, Array2<f64>);

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AffineCalibrator {
    #[serde(with = "crate::exact")]
    pub a: Array1<f64>,
    #[serde(with = "crate::exact")]
    pub b: Array1<f64>,
    #[serde(with = "crate::exact")]
    pub c: Array1<f64>,
}

impl AffineCalibrator {
    pub fn from_rows(rows: ArrayView2<f64>) -> Result<Self, ENNError> {
        if rows.nrows() != 3 {
            return Err(ENNError::InvalidShape {
                expected: vec![3, rows.ncols()],
                got: rows.shape().to_vec(),
            });
        }
        Ok(Self {
            a: rows.row(0).to_owned(),
            b: rows.row(1).to_owned(),
            c: rows.row(2).to_owned(),
        })
    }

    pub fn from_coefficients(
        a: ArrayView1<f64>,
        b: ArrayView1<f64>,
        c: ArrayView1<f64>,
    ) -> Result<Self, ENNError> {
        if a.len() != b.len() || b.len() != c.len() {
            return Err(ENNError::InvalidShape {
                expected: vec![a.len()],
                got: vec![b.len(), c.len()],
            });
        }
        Ok(Self {
            a: a.to_owned(),
            b: b.to_owned(),
            c: c.to_owned(),
        })
    }

    pub fn identity(num_metrics: usize) -> Self {
        Self {
            a: Array1::zeros(num_metrics),
            b: Array1::ones(num_metrics),
            c: Array1::ones(num_metrics),
        }
    }

    pub fn fit(
        mu: ArrayView2<f64>,
        y: ArrayView2<f64>,
        se: Option<ArrayView2<f64>>,
    ) -> Result<Self, ENNError> {
        if mu.shape() != y.shape() {
            return Err(ENNError::InvalidShape {
                expected: y.shape().to_vec(),
                got: mu.shape().to_vec(),
            });
        }
        if let Some(se) = se.filter(|se| se.shape() != mu.shape()) {
            return Err(ENNError::InvalidShape {
                expected: mu.shape().to_vec(),
                got: se.shape().to_vec(),
            });
        }
        let mut out = Self::identity(mu.ncols());
        for j in 0..mu.ncols() {
            let line = CentredLine::fit(mu.column(j), y.column(j));
            (out.a[j], out.b[j]) = (line.intercept(), line.slope);
            if let Some(se) = se {
                out.c[j] = rms_ratio(line.residuals(mu.column(j), y.column(j)), se.column(j));
            }
        }
        Ok(out)
    }

    pub fn map_mu(&self, mu: &Array2<f64>) -> Result<Array2<f64>, ENNError> {
        map_mu_with(coeff_slice(&self.a)?, coeff_slice(&self.b)?, mu.view())
    }

    pub fn apply_se(
        &self,
        se_epi: &Array2<f64>,
        se_ale: &Array2<f64>,
    ) -> Result<ScaledSe, ENNError> {
        scale_standard_errors(coeff_slice(&self.c)?, se_epi.view(), se_ale.view())
    }
}

pub(crate) fn coeff_slice(v: &Array1<f64>) -> Result<&[f64], ENNError> {
    v.as_slice().ok_or_else(|| {
        ENNError::InvalidParameter("calibrator coefficient is not contiguous".into())
    })
}

pub fn scale_matrix_columns(src: &Array2<f64>, c: &[f64]) -> Result<Array2<f64>, ENNError> {
    check_cols(c.len(), src.ncols())?;
    let mut scaled = src.clone();
    for i in 0..scaled.nrows() {
        for j in 0..scaled.ncols() {
            scaled[[i, j]] *= c[j];
        }
    }
    Ok(scaled)
}

pub fn scale_standard_errors(
    c: &[f64],
    se_epi: ArrayView2<f64>,
    se_ale: ArrayView2<f64>,
) -> Result<ScaledSe, ENNError> {
    if se_epi.shape() != se_ale.shape() {
        return Err(ENNError::InvalidShape {
            expected: se_epi.shape().to_vec(),
            got: se_ale.shape().to_vec(),
        });
    }
    let epi = scale_matrix_columns(&se_epi.to_owned(), c)?;
    let ale = scale_matrix_columns(&se_ale.to_owned(), c)?;
    let mut se = Array2::zeros(epi.raw_dim());
    for i in 0..se.nrows() {
        for j in 0..se.ncols() {
            let e = epi[[i, j]];
            let a = ale[[i, j]];
            se[[i, j]] = (e * e + a * a).sqrt();
        }
    }
    Ok((se, epi, ale))
}

pub fn sample_prefix<R: RngExt>(n: usize, p: usize, rng: &mut R) -> Vec<usize> {
    let p = p.min(n);
    let mut displaced: HashMap<usize, usize> = HashMap::with_capacity(p);
    let mut order = Vec::with_capacity(p);
    for i in 0..p {
        let j = i + rng.random_range(0..(n - i));
        let at_j = displaced.get(&j).copied().unwrap_or(j);
        let at_i = displaced.remove(&i).unwrap_or(i);
        if j != i {
            displaced.insert(j, at_i);
        }
        order.push(at_j);
    }
    order
}

const MU_ROUNDING_UNITS: f64 = 16.0;

struct CentredLine {
    mu_mean: f64,
    y_mean: f64,
    slope: f64,
}

impl CentredLine {
    const IDENTITY: Self = Self {
        mu_mean: 0.0,
        y_mean: 0.0,
        slope: 1.0,
    };

    fn fit(mu: ArrayView1<f64>, y: ArrayView1<f64>) -> Self {
        if mu.len() < 2 {
            return Self::IDENTITY;
        }
        let (mu_mean, y_mean) = (shifted_mean(mu), shifted_mean(y));
        let largest = mu.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        let spread = mu.iter().fold(0.0f64, |acc, v| acc.max((v - mu_mean).abs()));
        if spread <= MU_ROUNDING_UNITS * f64::EPSILON * largest {
            return Self::IDENTITY;
        }
        let (mut s_mumu, mut s_muy) = (0.0, 0.0);
        for (m, v) in mu.iter().zip(y) {
            let d = m - mu_mean;
            s_mumu += d * d;
            s_muy += d * (v - y_mean);
        }
        let line = Self {
            mu_mean,
            y_mean,
            slope: s_muy / s_mumu,
        };
        if line.slope.is_finite() && line.intercept().is_finite() {
            line
        } else {
            Self::IDENTITY
        }
    }

    fn intercept(&self) -> f64 {
        self.y_mean - self.slope * self.mu_mean
    }

    fn residuals<'a>(
        &'a self,
        mu: ArrayView1<'a, f64>,
        y: ArrayView1<'a, f64>,
    ) -> impl Iterator<Item = f64> + 'a {
        mu.into_iter()
            .zip(y)
            .map(|(m, v)| (v - self.y_mean) - self.slope * (m - self.mu_mean))
    }
}

fn shifted_mean(values: ArrayView1<f64>) -> f64 {
    let shift = values[0];
    shift + values.iter().map(|v| v - shift).sum::<f64>() / values.len() as f64
}

fn rms_ratio(residuals: impl Iterator<Item = f64>, se: ArrayView1<f64>) -> f64 {
    let n = se.len() as f64;
    let rms_r = (residuals.map(|r| r * r).sum::<f64>() / n).sqrt();
    let rms_s = (se.iter().map(|s| s * s).sum::<f64>() / n).sqrt();
    if rms_s.is_finite() && rms_s > 0.0 && rms_r.is_finite() {
        rms_r / rms_s
    } else {
        1.0
    }
}

pub fn map_mu_with(a: &[f64], b: &[f64], mu: ArrayView2<f64>) -> Result<Array2<f64>, ENNError> {
    check_cols(a.len(), mu.ncols())?;
    check_cols(b.len(), mu.ncols())?;
    let mut out = Array2::zeros(mu.raw_dim());
    for i in 0..mu.nrows() {
        for j in 0..mu.ncols() {
            out[[i, j]] = a[j] + b[j] * mu[[i, j]];
        }
    }
    Ok(out)
}

pub fn map_draws_with(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    draws: ArrayView2<f64>,
    mu: ArrayView2<f64>,
) -> Result<Array2<f64>, ENNError> {
    check_cols(a.len(), draws.ncols())?;
    check_cols(b.len(), draws.ncols())?;
    check_cols(c.len(), draws.ncols())?;
    if mu.shape() != draws.shape() {
        return Err(ENNError::InvalidShape {
            expected: draws.shape().to_vec(),
            got: mu.shape().to_vec(),
        });
    }
    let mut out = Array2::zeros(draws.raw_dim());
    for i in 0..draws.nrows() {
        for j in 0..draws.ncols() {
            out[[i, j]] = a[j] + b[j] * mu[[i, j]] + c[j] * (draws[[i, j]] - mu[[i, j]]);
        }
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
pub fn apply_normal(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    mu: ArrayView2<f64>,
    se_epi: ArrayView2<f64>,
    se_ale: ArrayView2<f64>,
) -> Result<(Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>), ENNError> {
    if se_epi.shape() != mu.shape() || se_ale.shape() != mu.shape() {
        return Err(ENNError::InvalidShape {
            expected: mu.shape().to_vec(),
            got: se_epi.shape().to_vec(),
        });
    }
    let (se, epi, ale) = scale_standard_errors(c, se_epi, se_ale)?;
    let mu_p = map_mu_with(a, b, mu)?;
    Ok((mu_p, se, epi, ale))
}

fn check_cols(got: usize, expect: usize) -> Result<(), ENNError> {
    if got == expect {
        Ok(())
    } else {
        Err(ENNError::InvalidShape {
            expected: vec![expect],
            got: vec![got],
        })
    }
}

#[cfg(test)]
mod se_tests {
    use super::AffineCalibrator;
    use ndarray::array;

    fn grid_columns() -> (ndarray::Array2<f64>, ndarray::Array2<f64>, ndarray::Array2<f64>) {
        let unit = 2f64.powi(-20);
        let grid = |v: f64| (v / unit).round() * unit;
        let mu = ndarray::Array2::from_shape_fn((40, 1), |(i, _)| grid((i as f64 * 0.7).sin()));
        let y = ndarray::Array2::from_shape_fn((40, 1), |(i, _)| {
            grid(0.3 + 0.8 * (i as f64 * 0.7).sin() + 0.2 * (i as f64 * 2.3).cos())
        });
        let se = ndarray::Array2::from_shape_fn((40, 1), |(i, _)| 0.1 + 0.01 * (i % 7) as f64);
        (mu, y, se)
    }

    #[test]
    fn a_constant_added_to_all_values_leaves_the_slope_and_error_factor_unchanged() {
        let (mu, y, se) = grid_columns();
        let fit = |c: f64| {
            AffineCalibrator::fit((&mu + c).view(), (&y + c).view(), Some(se.view())).unwrap()
        };
        let base = fit(0.0);
        assert!((base.b[0] - 0.8).abs() < 0.1 && base.c[0] > 0.5, "precondition: {base:?}");
        for c in [2f64.powi(20), 2f64.powi(27)] {
            let moved = fit(c);
            assert!((moved.b[0] / base.b[0] - 1.0).abs() < 1e-9, "C={c}: b {}", moved.b[0]);
            assert!((moved.c[0] / base.c[0] - 1.0).abs() < 1e-9, "C={c}: c {}", moved.c[0]);
            let a = base.a[0] + c * (1.0 - base.b[0]);
            assert!((moved.a[0] / a - 1.0).abs() < 1e-9, "C={c}: a {} vs {a}", moved.a[0]);
        }
    }

    #[test]
    fn a_mean_that_varies_only_by_rounding_keeps_the_identity_line() {
        let next = |v: f64| f64::from_bits(v.to_bits() + 1);
        for level in [1e-6, 1.0, 1e9] {
            let mu = array![[level], [next(level)], [level]];
            let y = array![[level + 1.0], [level - 1.0], [level + 1.0]];
            let cal = AffineCalibrator::fit(mu.view(), y.view(), Some(array![[1.0], [1.0], [1.0]].view()))
                .unwrap();
            assert_eq!((cal.a[0], cal.b[0]), (0.0, 1.0), "level {level}");
            assert!((cal.c[0] - 1.0).abs() < 1e-6, "level {level}: c {}", cal.c[0]);
        }
    }

    #[test]
    fn calibration_scales_both_components_of_standard_error() {
        let cal = AffineCalibrator::from_rows(array![[1.0], [0.0], [2.0]].view()).unwrap();
        let (total, epi, ale) = cal.apply_se(&array![[3.0]], &array![[4.0]]).unwrap();
        assert_eq!(
            (total, epi, ale),
            (array![[10.0]], array![[6.0]], array![[8.0]])
        );
    }
}

#[cfg(test)]
mod sample_prefix_tests {
    use super::sample_prefix;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::collections::HashSet;

    fn dense_reference(n: usize, p: usize, rng: &mut StdRng) -> Vec<usize> {
        let p = p.min(n);
        let mut order: Vec<usize> = (0..n).collect();
        for i in 0..p {
            let j = i + rng.random_range(0..(n - i));
            order.swap(i, j);
        }
        order.truncate(p);
        order
    }

    #[test]
    fn sparse_matches_dense_fisher_yates_for_same_seed() {
        for seed in 0..30 {
            for (n, p) in [(1, 1), (5, 2), (10, 10), (100, 3), (100, 100), (7, 20)] {
                let sparse = sample_prefix(n, p, &mut StdRng::seed_from_u64(seed));
                let dense = dense_reference(n, p, &mut StdRng::seed_from_u64(seed));
                assert_eq!(sparse, dense, "seed={seed} n={n} p={p}");
            }
        }
    }

    #[test]
    fn result_is_distinct_in_range_and_clamped_to_n() {
        let mut rng = StdRng::seed_from_u64(3);
        let out = sample_prefix(10, 30, &mut rng);
        let unique: HashSet<usize> = out.iter().copied().collect();
        assert_eq!((out.len(), unique.len()), (10, 10));
        assert!(out.iter().all(|&k| k < 10));
    }

    #[test]
    fn empty_cases_return_empty() {
        let mut rng = StdRng::seed_from_u64(1);
        assert!(sample_prefix(0, 5, &mut rng).is_empty());
        assert!(sample_prefix(5, 0, &mut rng).is_empty());
    }

    #[test]
    fn huge_n_small_p_does_not_allocate_n() {
        let n = 1usize << 40;
        let out = sample_prefix(n, 100, &mut StdRng::seed_from_u64(10));
        let unique: HashSet<usize> = out.iter().copied().collect();
        assert_eq!(unique.len(), 100);
        assert!(out.iter().all(|&k| k < n));
    }
}

#[cfg(test)]
mod tests {
    use super::sample_prefix;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::collections::HashSet;

    #[test]
    fn sample_prefix_matches_dense_fisher_yates_and_scales_to_1e8() {
        for &(n, p) in &[(0, 5), (5, 0), (10, 4), (10, 10), (10, 15)] {
            let mut rng_sparse = StdRng::seed_from_u64(42);
            let mut rng_dense = StdRng::seed_from_u64(42);
            let sparse = sample_prefix(n, p, &mut rng_sparse);
            let p_eff = p.min(n);
            let mut dense: Vec<usize> = (0..n).collect();
            for i in 0..p_eff {
                let j = i + rng_dense.random_range(0..(n - i));
                dense.swap(i, j);
            }
            dense.truncate(p_eff);
            assert_eq!(sparse, dense);
        }
        let mut rng_big = StdRng::seed_from_u64(7);
        let big = sample_prefix(100_000_000, 100, &mut rng_big);
        assert_eq!(big.len(), 100);
        let uniq: HashSet<usize> = big.iter().copied().collect();
        assert_eq!(uniq.len(), 100);
        assert!(big.iter().all(|&i| i < 100_000_000));
    }
}
