use ndarray::{Array2, Array3};
use rand::RngExt;

use crate::calibration::AffineCalibrator;
use crate::distribution::ENNDistribution;
use crate::error::ENNError;
use crate::likelihood::{is_on_bound, Likelihood, Uncertainty};
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNParams, PosteriorFlags};

pub fn fit_calibrator<R: RngExt>(
    model: &EpistemicNearestNeighbors,
    params: &ENNParams,
    num_fit_samples: usize,
    rng: &mut R,
    kind: Uncertainty,
) -> Result<AffineCalibrator, ENNError> {
    model.require_single_trials("fit_calibrator")?;
    let n = model.len();
    let metrics = model.num_outputs();
    if n < 2 || num_fit_samples == 0 {
        return Ok(AffineCalibrator::identity(metrics));
    }
    let order = crate::calibration::sample_prefix(n, num_fit_samples.min(n), rng);
    let (x, y, _) = model.train_rows_at(&order)?;
    let flags = PosteriorFlags::new().with_exclude_nearest(true);
    let uncalibrated = params.clone().with_calibrator(None);
    let post = model.posterior(&x.view(), &uncalibrated, &flags)?;
    let mu = to_2d(post.latent_mean())?;
    let se = to_2d(&post.latent_se(kind))?;
    let mut cal = AffineCalibrator::fit(mu.view(), y.view(), Some(se.view()))?;
    let s_epi = to_2d(&post.latent_se(Uncertainty::Epistemic))?;
    for (j, fam) in model.families().iter().enumerate() {
        if needs_likelihood_calibration(fam, &y.column(j).to_vec()) {
            let col = |a: &Array2<f64>| a.column(j).to_vec();
            let s = if fam.is_closed_form() { &se } else { &s_epi };
            let (a, b, c) = crate::calibration_counts::fit_likelihood_column(
                fam,
                &col(&mu),
                &col(s),
                &col(&y),
            );
            (cal.a[j], cal.b[j], cal.c[j]) = (a, b, c);
        }
    }
    Ok(cal)
}

fn needs_likelihood_calibration(fam: &Likelihood, y: &[f64]) -> bool {
    match *fam {
        Likelihood::Gaussian => false,
        Likelihood::Censored { lo, hi } => y.iter().any(|&v| is_on_bound(v, lo, hi)),
        Likelihood::Binomial { .. } | Likelihood::Poisson => true,
    }
}

pub fn calibrate_distribution(
    cal: &AffineCalibrator,
    out: &mut ENNDistribution,
) -> Result<(), ENNError> {
    let m = out.families().len();
    if cal.a.len() != m {
        return Err(ENNError::InvalidShape {
            expected: vec![m],
            got: vec![cal.a.len()],
        });
    }
    let (f, s_epi, s_ale) = out.latent_parts_mut();
    for (i, v) in f.iter_mut().enumerate() {
        *v = cal.a[i % m] + cal.b[i % m] * *v;
    }
    for s in [s_epi, s_ale] {
        for (i, v) in s.iter_mut().enumerate() {
            *v *= cal.c[i % m];
        }
    }
    Ok(())
}

pub fn apply_draws(
    cal: &AffineCalibrator,
    draws: &Array3<f64>,
    mu: &Array2<f64>,
) -> Result<Array3<f64>, ENNError> {
    let mut out = draws.clone();
    for seed in 0..draws.shape()[0] {
        let mapped = crate::calibration::map_draws_with(
            crate::calibration::coeff_slice(&cal.a)?,
            crate::calibration::coeff_slice(&cal.b)?,
            crate::calibration::coeff_slice(&cal.c)?,
            draws.slice(ndarray::s![seed, .., ..]),
            mu.view(),
        )?;
        out.slice_mut(ndarray::s![seed, .., ..]).assign(&mapped);
    }
    Ok(out)
}

pub(crate) fn calibrate_latent_draws(
    cal: &AffineCalibrator,
    draws: Array3<f64>,
    uncalibrated: &ENNDistribution,
) -> Result<Array3<f64>, ENNError> {
    let mu = to_2d(uncalibrated.latent_mean())?;
    apply_draws(cal, &draws, &mu)
}

fn to_2d(arr: &ndarray::ArrayD<f64>) -> Result<Array2<f64>, ENNError> {
    arr.clone()
        .into_dimensionality()
        .map_err(|e| ENNError::InvalidParameter(format!("Shape error: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn censored_columns_use_the_likelihood_fit_only_when_a_value_is_on_a_bound() {
        let unit = Likelihood::censored(0.0, 1.0).unwrap();
        assert!(!needs_likelihood_calibration(&unit, &[0.2, 0.5, 0.98]));
        assert!(needs_likelihood_calibration(&unit, &[0.2, 1.0]));
        assert!(needs_likelihood_calibration(&Likelihood::Poisson, &[1.0]));
        assert!(!needs_likelihood_calibration(&Likelihood::Gaussian, &[0.0]));
    }
}
