use ndarray::{Array2, ArrayView2};
use rand::seq::SliceRandom;
use rand::Rng;

use crate::acquisition::{ParetoAcquisition, RandomAcquisition, UCBAcquisition};
use crate::config::AcquisitionConfig;
use crate::distribution::as_matrix;
use crate::error::ENNError;
use crate::likelihood::Uncertainty;
use crate::optimizer::Optimizer;
use crate::util::argmax_random_tie;

pub(super) fn select_with_random(
    x_cand: &ArrayView2<f64>,
    num_arms: usize,
    rng: &mut dyn Rng,
) -> Result<Array2<f64>, ENNError> {
    let random_acq = RandomAcquisition;
    let indices = random_acq
        .select(x_cand.nrows(), num_arms, rng)
        .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
    Ok(select_by_indices(x_cand, &indices))
}

pub(super) fn pick_distinct_per_draw(scores: &Array2<f64>, rng: &mut dyn Rng) -> Vec<usize> {
    let mut indices: Vec<usize> = Vec::with_capacity(scores.nrows());
    for draw in scores.rows() {
        let mut draw_scores = draw.to_vec();
        for &prev in &indices {
            draw_scores[prev] = f64::NEG_INFINITY;
        }
        indices.push(argmax_random_tie(&draw_scores, rng));
    }
    indices
}

pub(super) fn select_with_thompson(
    optimizer: &Optimizer,
    surrogate: &(dyn crate::surrogate::Surrogate + Send + Sync),
    x_cand: &ArrayView2<f64>,
    num_arms: usize,
    rng: &mut dyn Rng,
) -> Result<Array2<f64>, ENNError> {
    let mut samples = surrogate.sample(x_cand, num_arms, rng)?;
    let n_candidates = x_cand.nrows();
    if optimizer.trust_region().is_morbo() {
        let families = surrogate.families();
        if !families.is_empty() {
            crate::likelihood::latent_draws_to_natural(&mut samples, &families);
        }
        let num_metrics = samples.shape()[2];
        let mut flat = ndarray::Array2::zeros((num_arms * n_candidates, num_metrics));
        for arm in 0..num_arms {
            for cand in 0..n_candidates {
                for m in 0..num_metrics {
                    flat[[arm * n_candidates + cand, m]] = samples[[arm, cand, m]];
                }
            }
        }

        let flat_scores = optimizer
            .trust_region()
            .morbo_scalarize(&flat.view(), false)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        let mut all_scores = ndarray::Array2::zeros((num_arms, n_candidates));
        for arm in 0..num_arms {
            for cand in 0..n_candidates {
                all_scores[[arm, cand]] = flat_scores[arm * n_candidates + cand];
            }
        }
        let indices = pick_distinct_per_draw(&all_scores, rng);
        return Ok(select_by_indices(x_cand, &indices));
    }

    let scores = samples.index_axis(ndarray::Axis(2), 0).to_owned();
    let indices = pick_distinct_per_draw(&scores, rng);
    Ok(select_by_indices(x_cand, &indices))
}

pub(super) fn select_with_ucb(
    optimizer: &Optimizer,
    surrogate: &(dyn crate::surrogate::Surrogate + Send + Sync),
    x_cand: &ArrayView2<f64>,
    num_arms: usize,
    beta: f64,
    rng: &mut dyn Rng,
) -> Result<Array2<f64>, ENNError> {
    let pred = surrogate.predict(x_cand)?;
    let (_, upper) = pred.bounds_at_z(beta, Uncertainty::Epistemic);
    let upper = as_matrix(upper)?;
    if optimizer.trust_region().is_morbo() {
        let scores = optimizer
            .trust_region()
            .morbo_scalarize(&upper.view(), false)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        let mut indices: Vec<usize> = (0..scores.len()).collect();
        indices.shuffle(rng);
        indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let selected: Vec<usize> = indices.into_iter().take(num_arms).collect();
        return Ok(select_by_indices(x_cand, &selected));
    }
    let (_, latent_upper) = pred.latent_bounds_at_z(beta, Uncertainty::Epistemic);
    let latent_upper = as_matrix(latent_upper)?;
    let ucb = UCBAcquisition::new(beta);
    let indices = ucb
        .select(&upper.column(0), Some(&latent_upper.column(0)), num_arms, rng)
        .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
    Ok(select_by_indices(x_cand, &indices))
}

pub(super) const PARETO_LEVEL: f64 = 0.95;

pub(super) fn select_with_pareto(
    surrogate: &(dyn crate::surrogate::Surrogate + Send + Sync),
    x_cand: &ArrayView2<f64>,
    num_arms: usize,
    rng: &mut dyn Rng,
) -> Result<Array2<f64>, ENNError> {
    let pred = surrogate.predict(x_cand)?;
    let center = as_matrix(pred.mean())?;
    let width = as_matrix(pred.confidence_width(PARETO_LEVEL, Uncertainty::Epistemic)?)?;
    let pareto = ParetoAcquisition::new();
    let indices = pareto
        .select(&center.view(), &width.view(), num_arms, rng)
        .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
    Ok(select_by_indices(x_cand, &indices))
}

pub(super) fn select_arms(
    optimizer: &Optimizer,
    x_cand: &ArrayView2<f64>,
    num_arms: usize,
    rng: &mut dyn Rng,
) -> Result<Array2<f64>, ENNError> {
    let config = optimizer.config().acquisition;

    match config {
        AcquisitionConfig::Random => select_with_random(x_cand, num_arms, rng),
        AcquisitionConfig::Thompson => match optimizer.surrogate() {
            Some(s) => select_with_thompson(optimizer, s, x_cand, num_arms, rng),
            None => select_with_random(x_cand, num_arms, rng),
        },
        AcquisitionConfig::UCB { beta } => match optimizer.surrogate() {
            Some(s) => select_with_ucb(optimizer, s, x_cand, num_arms, beta, rng),
            None => select_with_random(x_cand, num_arms, rng),
        },
        AcquisitionConfig::Pareto => match optimizer.surrogate() {
            Some(s) => select_with_pareto(s, x_cand, num_arms, rng),
            None => select_with_random(x_cand, num_arms, rng),
        },
    }
}

pub(super) fn select_by_indices(x: &ArrayView2<f64>, indices: &[usize]) -> Array2<f64> {
    use ndarray::Axis;
    let rows: Vec<_> = indices.iter().map(|&i| x.row(i).to_owned()).collect();
    ndarray::stack(Axis(0), &rows.iter().map(|r| r.view()).collect::<Vec<_>>())
        .expect("stack should succeed for same-shaped rows")
}

#[cfg(test)]
mod distinct_pick_tests {
    use super::pick_distinct_per_draw;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn draws_that_share_an_argmax_still_pick_distinct_candidates() {
        let mut rng = StdRng::seed_from_u64(0);
        let scores = array![[0.1, 0.9, 0.5], [0.2, 0.8, 0.7], [0.3, 0.9, 0.1]];
        assert_eq!(pick_distinct_per_draw(&scores, &mut rng), vec![1, 2, 0]);
    }
}
