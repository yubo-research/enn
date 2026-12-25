use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::likelihood::{LatentPrior, Likelihood};
use crate::model::EpistemicNearestNeighbors;
use crate::params::ENNParams;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Prior {
    precision: f64,
    y_mean: Option<Array1<f64>>,
    y_scale: Array1<f64>,
}

impl Prior {
    pub(crate) fn of_model(model: &EpistemicNearestNeighbors, params: &ENNParams) -> Self {
        Self {
            precision: params.prior_precision(),
            y_mean: model.moments().mean(model.families()),
            y_scale: model.y_scale().clone(),
        }
    }

    pub(crate) fn with_whatif(
        model: &EpistemicNearestNeighbors,
        y_whatif: &ArrayView2<f64>,
        params: &ENNParams,
    ) -> Self {
        let mut moments = model.moments().clone();
        moments.accumulate(*y_whatif);
        Self {
            precision: params.prior_precision(),
            y_mean: moments.mean(model.families()),
            y_scale: moments.scale(model.families()),
        }
    }

    #[cfg(test)]
    pub(crate) fn new(params: &ENNParams, y_mean: Array1<f64>, y_scale: Array1<f64>) -> Self {
        Self {
            precision: params.prior_precision(),
            y_mean: Some(y_mean),
            y_scale,
        }
    }

    pub(crate) fn precision(&self) -> f64 {
        self.precision
    }

    pub(crate) fn y_mean(&self, m: usize) -> f64 {
        self.y_mean.as_ref().map_or(0.0, |mean| mean[m])
    }

    pub(crate) fn y_scale(&self) -> ArrayView1<'_, f64> {
        self.y_scale.view()
    }

    pub(crate) fn latent_mean(&self, fam: &Likelihood, m: usize) -> f64 {
        self.y_mean.as_ref().map_or(0.0, |mean| fam.link(mean[m]))
    }

    pub(crate) fn latent_se(&self, m: usize) -> f64 {
        self.y_scale[m] / self.precision.sqrt()
    }

    pub(crate) fn scaled(&self, fam: &Likelihood, m: usize) -> LatentPrior {
        LatentPrior {
            precision: self.precision,
            centre: self.latent_mean(fam, m) / self.y_scale[m],
        }
    }
}
