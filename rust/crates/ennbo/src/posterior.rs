mod batch;
mod censored;
mod computation;
mod counts;
mod draw_compute;
mod dual_api;
mod light;
mod neighbor;
pub mod neighbor_dist;
mod prior;
pub(crate) use neighbor::get_neighbor_data;
pub(crate) use neighbor::index_search;

use ndarray::{Array2, Array3, ArrayView1, ArrayView2};

use self::neighbor::get_conditional_neighbor_data;
pub(crate) use self::prior::Prior;
use crate::draw::DrawInternals;
use crate::error::{ENNError, EPS_VAR};
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNParams, PosteriorFlags};
use crate::stats::WeightedStats;

pub(crate) fn se_from_variance_components(
    epistemic_var: f64,
    aleatoric_var: f64,
    y_scale: f64,
) -> (f64, f64, f64) {
    let sum = epistemic_var + aleatoric_var;
    if sum < EPS_VAR {
        let se = EPS_VAR.sqrt() * y_scale;
        (se, se, 0.0)
    } else {
        let se = sum.sqrt() * y_scale;
        let se_epi = epistemic_var.sqrt() * y_scale;
        let se_ale = aleatoric_var.sqrt() * y_scale;
        (se, se_epi, se_ale)
    }
}

pub struct WeightedPosteriorData<'a> {
    pub dist2s: &'a ArrayView2<'a, f64>,
    pub idx: &'a [Vec<usize>],
    pub y_neighbors: &'a ArrayView2<'a, f64>,
    pub params: &'a ENNParams,
    pub yvar_neighbors_override: Option<&'a Array2<f64>>,
}

pub(crate) fn compute_weighted_posterior(
    model: &EpistemicNearestNeighbors,
    data: WeightedPosteriorData<'_>,
    prior: &Prior,
) -> Result<DrawInternals, ENNError> {
    let y_scale = prior.y_scale();

    let yvar_neighbors: Option<Array2<f64>> = if let Some(ov) = data.yvar_neighbors_override {
        Some(ov.clone())
    } else if model.has_yvar() {
        let n_query = data.dist2s.nrows();

        let k = if data.idx.is_empty() {
            0
        } else {
            data.idx[0].len()
        };
        let n_train = model.num_obs();
        let mut yvar_neighbors = Array2::zeros((n_query * k, model.num_metrics()));
        for i in 0..n_query {
            for (j, &neighbor_idx) in data.idx[i].iter().enumerate() {
                if neighbor_idx < n_train {
                    let yvar_row = model
                        .rows()
                        .row_yvar(neighbor_idx)
                        .expect("row_yvar")
                        .expect("yvar");
                    for m in 0..model.num_metrics() {
                        yvar_neighbors[[i * k + j, m]] = yvar_row[m];
                    }
                }
            }
        }
        Some(yvar_neighbors)
    } else {
        None
    };

    let yvar_view = yvar_neighbors.as_ref().map(|v| v.view());
    let w = neighbor_weights(data.dist2s, yvar_view, data.params, &y_scale);
    let mut stats = stats_from_weights(
        &w,
        data.dist2s,
        data.y_neighbors,
        yvar_view,
        data.params,
        prior,
    );
    counts::apply_count_families(
        model,
        data.dist2s,
        data.y_neighbors,
        data.params,
        prior,
        &mut stats,
    );
    censored::apply_censored_families(
        model.families(),
        &w.view(),
        data.y_neighbors,
        prior,
        &mut stats,
    );

    Ok(DrawInternals::new(
        data.idx.to_vec(),
        stats.w_normalized,
        stats.l2,
        stats.mu,
        stats.se,
        stats.se_epi,
        stats.se_ale,
    ))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn stats_from_neighbor_weights(
    w: &Array2<f64>,
    y_neighbors: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    n_query: usize,
    k: usize,
    num_metrics: usize,
    params: &ENNParams,
    prior: &Prior,
) -> (
    Array3<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
) {
    let aleatoric_scale = params.aleatoric_variance_scale;
    let tau = prior.precision();
    let y_scale = prior.y_scale();
    let y_scale_sq: Vec<f64> = y_scale.iter().map(|&v| v * v).collect();
    let yvar_ref = yvar_neighbors.as_ref();
    let mut w_normalized = Array3::zeros((n_query, k, num_metrics));
    let mut l2 = Array2::zeros((n_query, num_metrics));
    let mut mu = Array2::zeros((n_query, num_metrics));
    let mut se = Array2::zeros((n_query, num_metrics));
    let mut se_epi = Array2::zeros((n_query, num_metrics));
    let mut se_ale = Array2::zeros((n_query, num_metrics));

    for i in 0..n_query {
        for m in 0..num_metrics {
            let base_idx = i * k;
            let norm = (0..k).fold(tau, |acc, j| acc + w[[base_idx + j, m]]);
            let inv_norm = 1.0 / norm;

            let mut l2_sq = 0.0;
            let mut mu_val = 0.0;

            for j in 0..k {
                let w_norm = w[[base_idx + j, m]] * inv_norm;
                w_normalized[[i, j, m]] = w_norm;
                l2_sq += w_norm * w_norm;
                mu_val += w_norm * y_neighbors[[base_idx + j, m]];
            }

            l2[[i, m]] = l2_sq.sqrt();
            mu[[i, m]] = mu_val + tau * inv_norm * prior.y_mean(m);

            let epistemic_var = inv_norm;

            let mut aleatoric_var = 0.0;
            for j in 0..k {
                let var_ale_j = aleatoric_scale
                    + if let Some(yv) = yvar_ref {
                        yv[[base_idx + j, m]] / y_scale_sq[m]
                    } else {
                        0.0
                    };
                aleatoric_var += w_normalized[[i, j, m]] * var_ale_j;
            }

            let (se_val, se_epi_val, se_ale_val) =
                se_from_variance_components(epistemic_var, aleatoric_var, y_scale[m]);
            se[[i, m]] = se_val;
            se_epi[[i, m]] = se_epi_val;
            se_ale[[i, m]] = se_ale_val;
        }
    }

    (w_normalized, l2, mu, se, se_epi, se_ale)
}

#[cfg(test)]
pub(crate) fn compute_weighted_stats_impl(
    dist2s: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    params: &ENNParams,
    prior: &Prior,
) -> Result<WeightedStats, ENNError> {
    let w = neighbor_weights(dist2s, yvar_neighbors, params, &prior.y_scale());
    Ok(stats_from_weights(
        &w,
        dist2s,
        y_neighbors,
        yvar_neighbors,
        params,
        prior,
    ))
}

pub(crate) fn neighbor_weights(
    dist2s: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    params: &ENNParams,
    y_scale: &ArrayView1<f64>,
) -> Array2<f64> {
    let (n_query, k, num_metrics) = (dist2s.nrows(), dist2s.ncols(), y_scale.len());
    let mut w = Array2::zeros((n_query * k, num_metrics));
    for i in 0..n_query {
        for j in 0..k {
            let var_epi_ij = params.epistemic_variance_scale * dist2s[[i, j]];
            let idx = i * k + j;
            for m in 0..num_metrics {
                let var_y = yvar_neighbors.map_or(0.0, |yv| yv[[idx, m]] / (y_scale[m] * y_scale[m]));
                w[[idx, m]] = 1.0 / (EPS_VAR + var_epi_ij + params.aleatoric_variance_scale + var_y);
            }
        }
    }
    w
}

fn stats_from_weights(
    w: &Array2<f64>,
    dist2s: &ArrayView2<f64>,
    y_neighbors: &ArrayView2<f64>,
    yvar_neighbors: Option<ArrayView2<f64>>,
    params: &ENNParams,
    prior: &Prior,
) -> WeightedStats {
    let (n_query, k, num_metrics) = (dist2s.nrows(), dist2s.ncols(), prior.y_scale().len());
    let (w_normalized, l2, mu, se, se_epi, se_ale) = stats_from_neighbor_weights(
        w,
        y_neighbors,
        yvar_neighbors,
        n_query,
        k,
        num_metrics,
        params,
        prior,
    );
    WeightedStats::new(w_normalized, l2, mu, se, se_epi, se_ale)
}

pub fn compute_posterior_internals(
    model: &EpistemicNearestNeighbors,
    x: &ArrayView2<f64>,
    params: &ENNParams,
    flags: &PosteriorFlags,
) -> Result<DrawInternals, ENNError> {
    if x.ncols() != model.num_dim() {
        return Err(ENNError::InvalidShape {
            expected: vec![x.nrows(), model.num_dim()],
            got: x.shape().to_vec(),
        });
    }

    crate::util::check_finite_query(x)?;

    let prior = Prior::of_model(model, params);
    if model.num_obs() == 0 {
        return Ok(empty_posterior_internals(model, x.nrows(), &prior));
    }

    let neighbor_data = get_neighbor_data(model, x, params, flags.exclude_nearest)?;

    if let Some(data) = neighbor_data {
        let wp_data = WeightedPosteriorData {
            dist2s: &data.dist2s.view(),
            idx: &data.idx,
            y_neighbors: &data.y_neighbors.view(),
            params,
            yvar_neighbors_override: None,
        };
        compute_weighted_posterior(model, wp_data, &prior)
    } else {
        Ok(empty_posterior_internals(model, x.nrows(), &prior))
    }
}

pub fn compute_conditional_posterior_internals(
    model: &EpistemicNearestNeighbors,
    x: &ArrayView2<f64>,
    x_whatif: &ArrayView2<f64>,
    y_whatif: &ArrayView2<f64>,
    params: &ENNParams,
    flags: &PosteriorFlags,
) -> Result<DrawInternals, ENNError> {
    if x_whatif.nrows() == 0 {
        return compute_posterior_internals(model, x, params, flags);
    }

    let validation_err: Option<ENNError> = if x.iter().any(|v| !v.is_finite())
        || x_whatif.iter().any(|v| !v.is_finite())
        || y_whatif.iter().any(|v| !v.is_finite())
    {
        Some(ENNError::InvalidParameter(
            "NaN or Inf not allowed in x, x_whatif, or y_whatif".to_string(),
        ))
    } else if x.ncols() != model.num_dim() {
        Some(ENNError::InvalidShape {
            expected: vec![x.nrows(), model.num_dim()],
            got: x.shape().to_vec(),
        })
    } else if x_whatif.ncols() != model.num_dim() {
        Some(ENNError::InvalidShape {
            expected: vec![x_whatif.nrows(), model.num_dim()],
            got: x_whatif.shape().to_vec(),
        })
    } else if y_whatif.ncols() != model.num_metrics() {
        Some(ENNError::InvalidShape {
            expected: vec![y_whatif.nrows(), model.num_metrics()],
            got: y_whatif.shape().to_vec(),
        })
    } else if x_whatif.nrows() != y_whatif.nrows() {
        Some(ENNError::InvalidParameter(
            "x_whatif and y_whatif must have same number of rows".to_string(),
        ))
    } else {
        None
    };
    if let Some(e) = validation_err {
        return Err(e);
    }

    let batch_size = x.nrows();
    let neighbor_data = get_conditional_neighbor_data(model, x, x_whatif, y_whatif, params, flags)?;

    let prior = Prior::with_whatif(model, y_whatif, params);
    if let Some(data) = neighbor_data {
        let wp_data = WeightedPosteriorData {
            dist2s: &data.dist2s.view(),
            idx: &data.idx,
            y_neighbors: &data.y_neighbors.view(),
            params,
            yvar_neighbors_override: None,
        };
        compute_weighted_posterior(model, wp_data, &prior)
    } else {
        Ok(empty_posterior_internals(model, batch_size, &prior))
    }
}

pub(crate) fn empty_posterior_internals(
    model: &EpistemicNearestNeighbors,
    batch_size: usize,
    prior: &Prior,
) -> DrawInternals {
    let metrics = model.num_metrics();
    let mut mu = Array2::zeros((batch_size, metrics));
    let mut se = Array2::zeros((batch_size, metrics));
    for (m, fam) in model.families().iter().enumerate() {
        mu.column_mut(m).fill(prior.latent_mean(fam, m));
        se.column_mut(m).fill(prior.latent_se(m));
    }
    let l2 = Array2::zeros((batch_size, metrics));
    DrawInternals::new(
        vec![vec![]; batch_size],
        Array3::zeros((batch_size, 0, metrics)),
        l2,
        mu,
        se.clone(),
        se,
        Array2::zeros((batch_size, metrics)),
    )
}

#[cfg(test)]
#[path = "posterior/tests_core.rs"]
mod tests_core;

#[cfg(test)]
#[path = "posterior/tests_conditional.rs"]
mod tests_conditional;

#[cfg(test)]
#[path = "posterior/tests_families.rs"]
mod tests_families;

#[cfg(test)]
#[path = "posterior/tests_tau.rs"]
mod tests_tau;

#[cfg(test)]
#[path = "posterior/tests_prior.rs"]
mod tests_prior;
