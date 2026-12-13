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
        let (n, m) = (mu.nrows(), mu.ncols());
        let mut a = Array1::zeros(m);
        let mut b = Array1::ones(m);
        if n >= 2 {
            for j in 0..m {
                let (s_mu, s_y, s_mumu, s_muy) = col_sums(&mu, &y, j);
                let det = n as f64 * s_mumu - s_mu * s_mu;
                let scale = (n as f64 * s_mumu).abs().max(1.0);
                if det.is_finite() && det.abs() >= 1e-18 * scale {
                    let aj = (s_mumu * s_y - s_mu * s_muy) / det;
                    let bj = (n as f64 * s_muy - s_mu * s_y) / det;
                    if aj.is_finite() && bj.is_finite() {
                        a[j] = aj;
                        b[j] = bj;
                    }
                }
            }
        }
        let c = match se {
            Some(se) if se.shape() == mu.shape() => residual_c(&mu, &se, &y, &a, &b),
            Some(se) => {
                return Err(ENNError::InvalidShape {
                    expected: mu.shape().to_vec(),
                    got: se.shape().to_vec(),
                });
            }
            None => Array1::ones(m),
        };
        Ok(Self { a, b, c })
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

fn col_sums(mu: &ArrayView2<f64>, y: &ArrayView2<f64>, j: usize) -> (f64, f64, f64, f64) {
    let mut s_mu = 0.0;
    let mut s_y = 0.0;
    let mut s_mumu = 0.0;
    let mut s_muy = 0.0;
    for i in 0..mu.nrows() {
        let mj = mu[[i, j]];
        let yj = y[[i, j]];
        s_mu += mj;
        s_y += yj;
        s_mumu += mj * mj;
        s_muy += mj * yj;
    }
    (s_mu, s_y, s_mumu, s_muy)
}

fn residual_c(
    mu: &ArrayView2<f64>,
    se: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    a: &Array1<f64>,
    b: &Array1<f64>,
) -> Array1<f64> {
    let m = mu.ncols();
    let mut c = Array1::ones(m);
    for j in 0..m {
        let mut ss_r = 0.0;
        let mut ss_s = 0.0;
        let n = mu.nrows() as f64;
        for i in 0..mu.nrows() {
            let pred = a[j] + b[j] * mu[[i, j]];
            let resid = y[[i, j]] - pred;
            ss_r += resid * resid;
            ss_s += se[[i, j]] * se[[i, j]];
        }
        let rms_r = (ss_r / n).sqrt();
        let rms_s = (ss_s / n).sqrt();
        c[j] = if rms_s.is_finite() && rms_s > 0.0 && rms_r.is_finite() {
            rms_r / rms_s
        } else {
            1.0
        };
    }
    c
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
