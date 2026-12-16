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
use super::neighbor_select::idx_nested_to_array2;
use super::{compute_conditional_posterior_internals, compute_posterior_internals};
use crate::calibration::AffineCalibrator;
use crate::error::ENNError;
use crate::model::EpistemicNearestNeighbors;
use crate::distribution::ENNDistribution;
use crate::draw::DrawInternals;
use crate::likelihood::{check_rows, latent_draws_to_natural};
use crate::params::{ENNParams, PosteriorFlags};
use crate::traits::PosteriorComputation;

impl EpistemicNearestNeighbors {
    pub(crate) fn posterior_latent(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNDistribution, ENNError> {
        crate::util::check_finite_query(x)?;
        let internals = compute_posterior_internals(self, x, params, flags)?;
        self.latent_distribution(&internals)
    }

    fn latent_distribution(&self, internals: &DrawInternals) -> Result<ENNDistribution, ENNError> {
        ENNDistribution::new(
            self.families().to_vec(),
            internals.mu.clone().into_dyn(),
            internals.se_epi.clone().into_dyn(),
            internals.se_ale.clone().into_dyn(),
            Some(idx_nested_to_array2(&internals.idx)),
        )
    }

    pub fn posterior(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNDistribution, ENNError> {
        let mut out = self.posterior_latent(x, params, flags)?;
        self.calibrate(&mut out, params)?;
        Ok(out)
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

    fn calibrate(&self, out: &mut ENNDistribution, params: &ENNParams) -> Result<(), ENNError> {
        if let Some(cal) = self.checked_calibrator(params)? {
            crate::surrogate_affine::calibrate_distribution(cal, out)?;
        }
        Ok(())
    }

    fn calibrate_batch(
        &self,
        out: &mut ENNDistribution,
        paramss: &[ENNParams],
    ) -> Result<(), ENNError> {
        for (entry, params) in paramss.iter().enumerate() {
            let Some(cal) = self.checked_calibrator(params)? else {
                continue;
            };
            let mut slice = out.batch_entry(entry);
            crate::surrogate_affine::calibrate_distribution(cal, &mut slice)?;
            out.assign_batch_entry(entry, &slice);
        }
        Ok(())
    }

    fn calibrated_latent_draws(
        &self,
        draws: Array3<f64>,
        params: &ENNParams,
        uncalibrated_posterior: impl FnOnce(&ENNParams) -> Result<ENNDistribution, ENNError>,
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
        uncalibrated_posterior: impl FnOnce(&ENNParams) -> Result<ENNDistribution, ENNError>,
    ) -> Result<Array3<f64>, ENNError> {
        let mut draws = self.calibrated_latent_draws(draws, params, uncalibrated_posterior)?;
        latent_draws_to_natural(&mut draws, self.families());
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
        let draws = self.calibrated_latent_draws(draws, params, |_| self.latent_distribution(&internals))?;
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
        latent_draws_to_natural(&mut draws, self.families());
        Ok((transpose_num_samples_last(draws), idx))
    }

    pub(crate) fn conditional_posterior_latent(
        &self,
        x_whatif: &ArrayView2<f64>,
        y_whatif: &ArrayView2<f64>,
        yvar_whatif: Option<&ArrayView2<f64>>,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNDistribution, ENNError> {
        check_rows(self.families(), *y_whatif)?;
        let internals =
            compute_conditional_posterior_internals(self, x, x_whatif, y_whatif, yvar_whatif, params, flags)?;
        let idx = idx_nested_to_array2(&internals.idx);
        ENNDistribution::from_internals(self.families(), internals, Some(idx))
    }

    pub fn conditional_posterior(
        &self,
        x_whatif: &ArrayView2<f64>,
        y_whatif: &ArrayView2<f64>,
        yvar_whatif: Option<&ArrayView2<f64>>,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNDistribution, ENNError> {
        let mut out = self.conditional_posterior_latent(x_whatif, y_whatif, yvar_whatif, x, params, flags)?;
        self.calibrate(&mut out, params)?;
        Ok(out)
    }

    pub fn batch_posterior(
        &self,
        x: &ArrayView2<f64>,
        paramss: &[ENNParams],
        flags: &PosteriorFlags,
    ) -> Result<ENNDistribution, ENNError> {
        crate::util::check_finite_query(x)?;
        let mut out = <Self as PosteriorComputation>::batch_posterior(self, x, paramss, flags)?;
        self.calibrate_batch(&mut out, paramss)?;
        Ok(out)
    }
}
