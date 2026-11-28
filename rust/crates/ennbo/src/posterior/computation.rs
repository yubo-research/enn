use ndarray::{Array3, ArrayView2};

use super::batch::batch_posterior_warped;
use super::compute_conditional_posterior_internals;
use super::draw_compute::draw_from_internals;
use crate::error::ENNError;
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNNormal, ENNParams, PosteriorFlags};
use crate::traits::PosteriorComputation;

impl PosteriorComputation for EpistemicNearestNeighbors {
    fn posterior(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        self.posterior_warped(x, params, flags)
    }

    fn batch_posterior(
        &self,
        x: &ArrayView2<f64>,
        paramss: &[ENNParams],
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        batch_posterior_warped(self, x, paramss, flags)
    }

    fn posterior_function_draw(
        &self,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        function_seeds: &[i64],
        flags: &PosteriorFlags,
    ) -> Result<(Array3<f64>, Vec<Vec<usize>>), ENNError> {
        EpistemicNearestNeighbors::posterior_function_draw(self, x, params, function_seeds, flags)
    }

    fn conditional_posterior(
        &self,
        x_whatif: &ArrayView2<f64>,
        y_whatif: &ArrayView2<f64>,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        flags: &PosteriorFlags,
    ) -> Result<ENNNormal, ENNError> {
        self.conditional_posterior_warped(x_whatif, y_whatif, x, params, flags)
    }

    fn conditional_posterior_function_draw(
        &self,
        x_whatif: &ArrayView2<f64>,
        y_whatif: &ArrayView2<f64>,
        x: &ArrayView2<f64>,
        params: &ENNParams,
        function_seeds: &[i64],
        flags: &PosteriorFlags,
    ) -> Result<(Array3<f64>, Vec<Vec<usize>>), ENNError> {
        if x_whatif.nrows() == 0 {
            return EpistemicNearestNeighbors::posterior_function_draw(
                self,
                x,
                params,
                function_seeds,
                flags,
            );
        }
        let (y_z, _) = self.warp_observations(y_whatif, None)?;
        let internals =
            compute_conditional_posterior_internals(self, x, x_whatif, &y_z.view(), params, flags)?;
        let draws = draw_from_internals(self, &internals, function_seeds)?;
        let draws = self.calibrate_published_draws(draws, params, |bare| {
            self.conditional_posterior(x_whatif, y_whatif, x, bare, flags)
        })?;
        Ok((draws, internals.idx))
    }
}
