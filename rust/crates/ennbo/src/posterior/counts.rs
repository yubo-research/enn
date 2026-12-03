use ndarray::ArrayView2;

use crate::likelihood::{count_weight, solve_latent, Likelihood, MIN_NEWTON_TAU};
use crate::model::EpistemicNearestNeighbors;
use crate::params::ENNParams;
use crate::stats::WeightedStats;

pub(super) fn apply_count_families(
    model: &EpistemicNearestNeighbors,
    dist2s: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    params: &ENNParams,
    stats: &mut WeightedStats,
) {
    for (m, fam) in model.families().iter().enumerate() {
        if !fam.is_closed_form() {
            let f0 = model.count_prior_mean(m);
            fit_metric(fam, m, f0, dist2s, y_neighbors, params, stats);
        }
    }
}

fn fit_metric(
    fam: &Likelihood,
    m: usize,
    f0: f64,
    dist2s: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    params: &ENNParams,
    stats: &mut WeightedStats,
) {
    let tau = params.tau.max(MIN_NEWTON_TAU);
    let k = dist2s.ncols();
    let mut w = vec![0.0; k];
    for i in 0..dist2s.nrows() {
        let (mut w_sum, mut wy) = (0.0, 0.0);
        for (j, wj) in w.iter_mut().enumerate() {
            *wj = count_weight(
                params.epistemic_variance_scale,
                params.aleatoric_variance_scale,
                dist2s[[i, j]],
            );
            w_sum += *wj;
            wy += *wj * y_neighbors[[i * k + j, m]];
        }
        let mode = solve_latent(fam, w_sum, wy, tau, f0);
        let var = fam.variance(mode.f);
        let inv_norm = mode.s * mode.s;
        let mut l2_sq = 0.0;
        for (j, wj) in w.iter().enumerate() {
            let wn = wj * var * inv_norm;
            stats.w_normalized[[i, j, m]] = wn;
            l2_sq += wn * wn;
        }
        stats.l2[[i, m]] = l2_sq.sqrt();
        stats.mu[[i, m]] = mode.f;
        stats.se[[i, m]] = mode.s;
        stats.se_epi[[i, m]] = mode.s;
        stats.se_ale[[i, m]] = 0.0;
    }
}
