use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::likelihood::{LatentPrior, Likelihood};
use crate::model::{family_scale, scale_from_moments, EpistemicNearestNeighbors};
use crate::params::ENNParams;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Prior {
    precision: f64,
    y_mean: Option<Array1<f64>>,
    y_scale: Array1<f64>,
}

impl Prior {
    pub(crate) fn of_model(model: &EpistemicNearestNeighbors, params: &ENNParams) -> Self {
        let (y_sum, _) = model.moments();
        Self {
            precision: params.prior_precision(),
            y_mean: column_mean(model.num_obs(), y_sum),
            y_scale: model.y_scale().clone(),
        }
    }

    pub(crate) fn with_whatif(
        model: &EpistemicNearestNeighbors,
        y_whatif: &ArrayView2<f64>,
        params: &ENNParams,
    ) -> Self {
        let (mut y_sum, mut y_sumsq) = model.moments();
        crate::model::accumulate_columns(&mut y_sum, &mut y_sumsq, *y_whatif);
        let n = model.num_obs() + y_whatif.nrows();
        let scale = scale_from_moments(n, y_sum.len(), &y_sum, &y_sumsq, 0.0);
        Self {
            precision: params.prior_precision(),
            y_mean: column_mean(n, y_sum),
            y_scale: family_scale(model.families(), scale),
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

fn column_mean(n: usize, y_sum: Array1<f64>) -> Option<Array1<f64>> {
    (n > 0).then(|| y_sum / n as f64)
}
