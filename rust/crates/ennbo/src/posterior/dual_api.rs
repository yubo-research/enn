use ndarray::{Array3, ArrayView2};

pub(crate) fn transpose_num_samples_last(draws: Array3<f64>) -> Array3<f64> {
    let (samples, batch, metrics) = draws.dim();
    let mut out = Array3::zeros((batch, metrics, samples));
    for s in 0..samples {
        for b in 0..batch {
            for m in 0..metrics {
                out[[b, m, s]] = draws[[s, b, m]];
            }
        }
    }
    out
}

use super::draw_compute::draw_from_internals;
use super::light::{compute_posterior_light, idx_nested_to_array2};
use super::{compute_conditional_posterior_internals, compute_posterior_internals};
use crate::calibration::AffineCalibrator;
use crate::error::ENNError;
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNNormal, ENNParams, PosteriorFlags};
use crate::traits::PosteriorComputation;
use crate::y_bounds::{clip_draws_3d, is_identity_bounds, validate_y_in_bounds};

impl EpistemicNearestNeighbors {
    pub(crate) fn posterior_latent(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        crate::util::check_finite_query(x)?;
        let (mu, se, se_epi, se_ale, idx) = if !flags.observation_noise && !self.has_yvar() {
            compute_posterior_light(self, x, params, flags)?
        } else {
            let internals = compute_posterior_internals(self, x, params, flags)?;
            (
                internals.mu,
                internals.se,
                internals.se_epi,
                internals.se_ale,
                idx_nested_to_array2(&internals.idx),
            )
        };
        Ok(ENNNormal::new(
            mu.into_dyn(),
            se.into_dyn(),
            se_epi.into_dyn(),
            se_ale.into_dyn(),
            Some(idx),
        ))
    }

    pub fn posterior(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        let mut out = self.posterior_latent(x, params, flags)?;
        self.calibrate_normal(&mut out, params)?;
        self.attach_bounds(&mut out);
        Ok(out)
    }

    fn attach_bounds(&self, out: &mut ENNNormal) {
        if !is_identity_bounds(self.y_bounds()) {
            out.y_bounds = Some(self.y_bounds().clone());
        }
    }

    fn checked_calibrator<'a>(
        &self,
        params: &'a ENNParams,
    ) -> Result<Option<&'a AffineCalibrator>, ENNError> {
        let Some(cal) = params.calibrator.as_deref() else {
            return Ok(None);
        };
        if cal.a.len() != self.num_metrics() {
            return Err(ENNError::InvalidParameter(format!(
                "calibrator has {} outputs but the model has {}",
                cal.a.len(),
                self.num_metrics()
            )));
        }
        Ok(Some(cal))
    }

    fn calibrate_normal(&self, out: &mut ENNNormal, params: &ENNParams) -> Result<(), ENNError> {
        if let Some(cal) = self.checked_calibrator(params)? {
            crate::surrogate_affine::calibrate_normal(cal, out)?;
        }
        Ok(())
    }

    fn calibrate_batch(&self, out: &mut ENNNormal, paramss: &[ENNParams]) -> Result<(), ENNError> {
        for (entry, params) in paramss.iter().enumerate() {
            let Some(cal) = self.checked_calibrator(params)? else {
                continue;
            };
            let mut slice = out.batch_entry(entry);
            crate::surrogate_affine::calibrate_normal(cal, &mut slice)?;
            out.assign_batch_entry(entry, &slice);
        }
        Ok(())
    }

    fn calibrated_latent_draws(
        &self,
        draws: Array3<f64>,
        params: &ENNParams,
        uncalibrated_posterior: impl FnOnce(&ENNParams) -> Result<ENNNormal, ENNError>,
    ) -> Result<Array3<f64>, ENNError> {
        let Some(cal) = self.checked_calibrator(params)? else {
            return Ok(draws);
        };
        let post = uncalibrated_posterior(&params.clone().with_calibrator(None))?;
        crate::surrogate_affine::calibrate_latent_draws(cal, draws, &post)
    }

    pub(super) fn publish_draws(
        &self,
        draws: Array3<f64>,
        params: &ENNParams,
        uncalibrated_posterior: impl FnOnce(&ENNParams) -> Result<ENNNormal, ENNError>,
    ) -> Result<Array3<f64>, ENNError> {
        let mut draws = self.calibrated_latent_draws(draws, params, uncalibrated_posterior)?;
        clip_draws_3d(&mut draws, self.y_bounds());
        Ok(transpose_num_samples_last(draws))
    }

    pub(crate) fn posterior_function_draw_latent(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        function_seeds: &[i64],
        flags: &PosteriorFlags,
    ) -> Result<(Array3<f64>, Vec<Vec<usize>>), ENNError> {
        let internals = compute_posterior_internals(self, x, params, flags)?;
        let draws = draw_from_internals(self, &internals, function_seeds)?;
        let draws =
            self.calibrated_latent_draws(draws, params, |bare| self.posterior(x, bare, flags))?;
        Ok((draws, internals.idx))
    }

    pub fn posterior_function_draw(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        function_seeds: &[i64],
        flags: &PosteriorFlags,
    ) -> Result<(Array3<f64>, Vec<Vec<usize>>), ENNError> {
        let (mut draws, idx) =
            self.posterior_function_draw_latent(x, params, function_seeds, flags)?;
        clip_draws_3d(&mut draws, self.y_bounds());
        Ok((transpose_num_samples_last(draws), idx))
    }

    pub(crate) fn conditional_posterior_latent(
        &self,
        x_whatif: &ArrayView2<f64>,
        y_whatif: &ArrayView2<f64>,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        validate_y_in_bounds(*y_whatif, self.y_bounds())?;
        let internals =
            compute_conditional_posterior_internals(self, x, x_whatif, y_whatif, params, flags)?;
        Ok(ENNNormal::new(
            internals.mu.into_dyn(),
            internals.se.into_dyn(),
            internals.se_epi.into_dyn(),
            internals.se_ale.into_dyn(),
            Some(idx_nested_to_array2(&internals.idx)),
        ))
    }

    pub fn conditional_posterior(
        &self,
        x_whatif: &ArrayView2<f64>,
        y_whatif: &ArrayView2<f64>,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        let mut out = self.conditional_posterior_latent(x_whatif, y_whatif, x, params, flags)?;
        self.calibrate_normal(&mut out, params)?;
        self.attach_bounds(&mut out);
        Ok(out)
    }

    pub fn batch_posterior(
        &self,
        x: &ArrayView2<f64>,
        paramss: &[ENNParams],
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        crate::util::check_finite_query(x)?;
        let mut out = <Self as PosteriorComputation>::batch_posterior(self, x, paramss, flags)?;
        self.calibrate_batch(&mut out, paramss)?;
        self.attach_bounds(&mut out);
        Ok(out)
    }
}
