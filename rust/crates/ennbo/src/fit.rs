use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::seq::index::sample;
use rand::RngExt;

use crate::error::ENNError;
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNParams, PosteriorFlags};
use crate::traits::PosteriorComputation;
use crate::y_bounds::censored_normal_logpdf;

fn validate_subsample_inputs(
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    p: usize,
    num_params: usize,
) -> Result<(), ENNError> {
    if x.ndim() != 2 {
        return Err(ENNError::InvalidShape {
            expected: vec![x.nrows(), x.ncols()],
            got: x.shape().to_vec(),
        });
    }
    if y.ndim() != 2 {
        return Err(ENNError::InvalidShape {
            expected: vec![y.nrows(), y.ncols()],
            got: y.shape().to_vec(),
        });
    }
    if x.nrows() != y.nrows() {
        return Err(ENNError::InvalidParameter(format!(
            "x and y must have same number of rows: {} vs {}",
            x.nrows(),
            y.nrows()
        )));
    }
    if p == 0 {
        return Err(ENNError::InvalidParameter(
            "P (num_samples) must be > 0".to_string(),
        ));
    }
    if num_params == 0 {
        return Err(ENNError::InvalidParameter(
            "paramss must be non-empty".to_string(),
        ));
    }
    Ok(())
}

fn compute_single_loglik(
    y_scaled: &ArrayView2<f64>,
    mu_i: &ArrayView2<f64>,
    se_i: &ArrayView2<f64>,
    bounds_scaled: &Array2<f64>,
) -> f64 {
    if !mu_i.iter().all(|v| v.is_finite()) || !se_i.iter().all(|v| v.is_finite()) {
        return f64::NEG_INFINITY;
    }
    if se_i.iter().any(|&v| v <= 0.0) {
        return f64::NEG_INFINITY;
    }

    let mut loglik = 0.0;
    for i in 0..y_scaled.nrows() {
        for j in 0..y_scaled.ncols() {
            loglik += censored_normal_logpdf(
                y_scaled[[i, j]],
                mu_i[[i, j]],
                se_i[[i, j]],
                bounds_scaled[[j, 0]],
                bounds_scaled[[j, 1]],
            );
        }
    }

    if loglik.is_finite() {
        loglik
    } else {
        f64::NEG_INFINITY
    }
}

fn scale_bounds(bounds: &Array2<f64>, y_std: &Array1<f64>) -> Array2<f64> {
    let mut out = bounds.clone();
    for j in 0..out.nrows() {
        out[[j, 0]] /= y_std[j];
        out[[j, 1]] /= y_std[j];
    }
    out
}

pub fn subsample_loglik_model<R: RngExt>(
    model: &EpistemicNearestNeighbors,
    paramss: &[ENNParams],
    p: usize,
    rng: &mut R,
    y_std: Option<&ArrayView1<f64>>,
) -> Result<Vec<f64>, ENNError> {
    let n = model.len();
    if n == 0 || paramss.is_empty() {
        return Ok(vec![0.0; paramss.len().max(1)]);
    }
    let p_actual = p.min(n);
    let indices: Vec<usize> = if p_actual == n {
        (0..n).collect()
    } else {
        sample(rng, n, p_actual).into_iter().collect()
    };

    let (x, y, _) = model.rows().train_rows_at(&indices)?;
    subsample_loglik(model, &x.view(), &y.view(), paramss, p, rng, y_std)
}

pub const DEFAULT_SUBSAMPLE_P: usize = 10;

pub fn subsample_loglik<R: RngExt>(
    model: &EpistemicNearestNeighbors,
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    paramss: &[ENNParams],
    p: usize,
    rng: &mut R,
    y_std: Option<&ArrayView1<f64>>,
) -> Result<Vec<f64>, ENNError> {
    validate_subsample_inputs(x, y, p, paramss.len())?;

    let n = x.nrows();
    if n == 0 || model.num_obs() <= 1 {
        return Ok(vec![0.0; paramss.len()]);
    }

    if !y.iter().all(|v| v.is_finite()) {
        return Ok(vec![f64::NEG_INFINITY; paramss.len()]);
    }

    let p_actual = p.min(n);

    let indices: Vec<usize> = if p_actual == n {
        (0..n).collect()
    } else {
        sample(rng, n, p_actual).into_iter().collect()
    };

    let num_metrics = y.ncols();
    let num_dim = x.ncols();
    let mut x_sel = Array2::zeros((p_actual, num_dim));
    let mut y_sel = Array2::zeros((p_actual, num_metrics));
    for (new_i, &old_i) in indices.iter().enumerate() {
        x_sel.row_mut(new_i).assign(&x.row(old_i));
        y_sel.row_mut(new_i).assign(&y.row(old_i));
    }

    let flags = PosteriorFlags::new()
        .with_exclude_nearest(true)
        .with_observation_noise(true);
    let post = PosteriorComputation::batch_posterior(model, &x_sel.view(), paramss, &flags)?;

    let num_params = paramss.len();
    let num_outputs = y_sel.ncols();

    let expected_shape = vec![num_params, p_actual, num_outputs];
    let mu_shape = post.mu.shape().to_vec();
    let se_shape = post.se.shape().to_vec();
    if mu_shape != expected_shape || se_shape != expected_shape {
        return Err(ENNError::InvalidShape {
            expected: expected_shape.clone(),
            got: mu_shape,
        });
    }

    let y_std_computed: Array1<f64> = if let Some(ys) = y_std {
        ys.to_owned()
    } else {
        y.std_axis(Axis(0), 0.0)
    };
    let y_std_safe: Array1<f64> = y_std_computed
        .iter()
        .map(|&v| if v.is_finite() && v > 0.0 { v } else { 1.0 })
        .collect();

    let bounds_scaled = scale_bounds(model.y_bounds(), &y_std_safe);
    let mut y_scaled = Array2::zeros(y_sel.raw_dim());

    let mut mu_scaled = Array2::zeros((num_params * p_actual, num_outputs));
    let mut se_scaled = Array2::zeros((num_params * p_actual, num_outputs));

    for i in 0..p_actual {
        for j in 0..num_outputs {
            let std_j = y_std_safe[j];
            y_scaled[[i, j]] = y_sel[[i, j]] / std_j;
            for pi in 0..num_params {
                let idx = pi * p_actual + i;
                mu_scaled[[idx, j]] = post.mu[[pi, i, j]] / std_j;
                se_scaled[[idx, j]] = post.se[[pi, i, j]] / std_j;
            }
        }
    }

    let mut logliks = Vec::with_capacity(num_params);
    for pi in 0..num_params {
        let start_idx = pi * p_actual;
        let mu_i = mu_scaled.slice(ndarray::s![start_idx..start_idx + p_actual, ..]);
        let se_i = se_scaled.slice(ndarray::s![start_idx..start_idx + p_actual, ..]);
        let ll = compute_single_loglik(&y_scaled.view(), &mu_i, &se_i, &bounds_scaled);
        logliks.push(ll);
    }

    Ok(logliks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitter::ENNFitter;
    use crate::test_helpers::test_epistemic_model_exact_unit_square as create_test_model;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn free(m: usize) -> Array2<f64> {
        crate::y_bounds::unbounded_bounds(m)
    }

    #[test]
    fn test_subsample_loglik_basic() {
        let model = create_test_model();
        let x = array![[0.5, 0.5], [0.2, 0.8]];
        let y = array![[1.0], [1.2]];
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let paramss = vec![params];
        let mut rng = StdRng::seed_from_u64(42);

        let logliks =
            subsample_loglik(&model, &x.view(), &y.view(), &paramss, 2, &mut rng, None).unwrap();

        assert_eq!(logliks.len(), 1);
        assert!(logliks[0].is_finite());
    }

    #[test]
    fn test_subsample_loglik_model_index_path() {
        let model = create_test_model();
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let paramss = vec![params];
        let mut rng = StdRng::seed_from_u64(99);
        let via_model = subsample_loglik_model(&model, &paramss, 2, &mut rng, None).unwrap();
        let mut rng2 = StdRng::seed_from_u64(99);
        let all: Vec<usize> = (0..model.len()).collect();
        let (full_x, full_y, _) = model.rows().train_rows_at(&all).unwrap();
        let via_views = subsample_loglik(
            &model,
            &full_x.view(),
            &full_y.view(),
            &paramss,
            2,
            &mut rng2,
            None,
        )
        .unwrap();
        assert_eq!(via_model.len(), via_views.len());
        assert!(via_model[0].is_finite());
        assert!(via_views[0].is_finite());
    }

    #[test]
    fn test_subsample_loglik_empty_model() {
        let train_x = array![[0.0, 0.0]];
        let train_y = array![[0.0]];
        let model = crate::test_helpers::test_model(train_x, train_y, None, false);

        let x = array![[0.5, 0.5]];
        let y = array![[1.0]];
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let paramss = vec![params];
        let mut rng = StdRng::seed_from_u64(42);

        let logliks =
            subsample_loglik(&model, &x.view(), &y.view(), &paramss, 2, &mut rng, None).unwrap();

        assert_eq!(logliks, vec![0.0]);
    }

    #[test]
    fn test_enn_fitter_ask_basic() {
        let model = create_test_model();
        let mut rng = StdRng::seed_from_u64(42);
        let mut fitter = ENNFitter::new(2);

        let result = fitter
            .ask(
                &model,
                &crate::fit_samples::test_search(3, 5, true),
                None,
                &mut rng,
            )
            .unwrap();

        assert_eq!(result.k_num_neighbors, 2);
        assert!(result.epistemic_variance_scale > 0.0);
        assert!(result.aleatoric_variance_scale >= 0.0);
    }

    #[test]
    fn test_enn_fitter_ask_with_warm_start() {
        let model = create_test_model();
        let mut rng = StdRng::seed_from_u64(42);
        let mut fitter = ENNFitter::new(2);

        let warm_start = ENNParams::new(2, 1.5, 0.2).unwrap();

        let result = fitter
            .ask(
                &model,
                &crate::fit_samples::test_search(3, 5, true),
                Some(&warm_start),
                &mut rng,
            )
            .unwrap();

        assert_eq!(result.k_num_neighbors, 2);
        assert!(result.epistemic_variance_scale > 0.0);
    }

    #[test]
    fn test_enn_fitter_ask_disable_aleatoric() {
        let model = create_test_model();
        let mut rng = StdRng::seed_from_u64(42);
        let mut fitter = ENNFitter::new(2);

        let result = fitter
            .ask(
                &model,
                &crate::fit_samples::test_search(3, 5, false),
                None,
                &mut rng,
            )
            .unwrap();

        assert_eq!(result.k_num_neighbors, 2);
        assert!(result.epistemic_variance_scale > 0.0);
        assert_eq!(result.aleatoric_variance_scale, 0.0);
    }

    #[test]
    fn test_enn_fitter_ask_multioutput() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
        let train_y = array![[0.0, 1.0], [1.0, 2.0], [1.0, 0.0], [2.0, 1.0], [1.0, 1.5]];
        let model = crate::test_helpers::test_model(train_x, train_y, None, false);

        let mut rng = StdRng::seed_from_u64(42);
        let mut fitter = ENNFitter::new(2);

        let result = fitter
            .ask(
                &model,
                &crate::fit_samples::test_search(3, 5, true),
                None,
                &mut rng,
            )
            .unwrap();

        assert_eq!(result.k_num_neighbors, 2);
        assert!(result.epistemic_variance_scale > 0.0);
    }

    #[test]
    fn test_subsample_loglik_invalid_p() {
        let model = create_test_model();
        let x = array![[0.5, 0.5]];
        let y = array![[1.0]];
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let paramss = vec![params];
        let mut rng = StdRng::seed_from_u64(42);

        let result = subsample_loglik(&model, &x.view(), &y.view(), &paramss, 0, &mut rng, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_subsample_loglik_mismatched_xy() {
        let model = create_test_model();
        let x = array![[0.5, 0.5], [0.2, 0.8]];
        let y = array![[1.0]];
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let paramss = vec![params];
        let mut rng = StdRng::seed_from_u64(42);

        let result = subsample_loglik(&model, &x.view(), &y.view(), &paramss, 2, &mut rng, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_subsample_inputs_empty_paramss() {
        let x = array![[0.5, 0.5]];
        let y = array![[1.0]];
        let err = validate_subsample_inputs(&x.view(), &y.view(), 1, 0).unwrap_err();
        assert!(err.to_string().contains("paramss must be non-empty"));
    }

    #[test]
    fn test_compute_single_loglik_gaussian_term_golden() {
        let y_scaled = array![[1.0]];
        let mu_i = array![[0.0]];
        let se_i = array![[1.0]];
        let ll = compute_single_loglik(&y_scaled.view(), &mu_i.view(), &se_i.view(), &free(1));
        let expected = -0.5 * ((2.0 * std::f64::consts::PI).ln() + 1.0);
        assert!((ll - expected).abs() < 1e-12);
    }

    #[test]
    fn test_subsample_loglik_custom_y_std_seed_11() {
        let model = create_test_model();
        let x = array![[0.5, 0.5], [0.2, 0.8]];
        let y = array![[1.0], [1.2]];
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let y_std = array![2.0];
        let mut rng = StdRng::seed_from_u64(11);
        let paramss = vec![params];
        let logliks = subsample_loglik(
            &model,
            &x.view(),
            &y.view(),
            &paramss,
            2,
            &mut rng,
            Some(&y_std.view()),
        )
        .unwrap();
        assert_eq!(logliks.len(), 1);
        assert!(logliks[0].is_finite());
        let again = subsample_loglik(
            &model,
            &x.view(),
            &y.view(),
            &paramss,
            2,
            &mut StdRng::seed_from_u64(11),
            Some(&y_std.view()),
        )
        .unwrap();
        assert!((logliks[0] - again[0]).abs() < 1e-12);
    }

    #[test]
    fn test_compute_single_loglik_nonfinite_and_nonpositive_se() {
        let y = array![[1.0]];
        let mu_bad = array![[f64::NAN]];
        let se_ok = array![[1.0]];
        assert_eq!(
            compute_single_loglik(&y.view(), &mu_bad.view(), &se_ok.view(), &free(1)),
            f64::NEG_INFINITY
        );

        let mu_ok = array![[1.0]];
        let se_bad = array![[0.0]];
        assert_eq!(
            compute_single_loglik(&y.view(), &mu_ok.view(), &se_bad.view(), &free(1)),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn test_compute_single_loglik_overflow_sum_is_neg_infinity() {
        let y = array![[1e308]];
        let mu = array![[-1e308]];
        let se = array![[1e-308]];
        assert_eq!(
            compute_single_loglik(&y.view(), &mu.view(), &se.view(), &free(1)),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn test_subsample_loglik_nonfinite_y_scores_neg_infinity() {
        let model = create_test_model();
        let x = array![[0.0, 0.0], [1.0, 1.0]];
        let y = array![[1.0], [f64::NAN]];
        let params = ENNParams::new(2, 1.0, 0.1).unwrap();
        let paramss = vec![params.clone(), params];
        let mut rng = StdRng::seed_from_u64(0);
        let logliks =
            subsample_loglik(&model, &x.view(), &y.view(), &paramss, 2, &mut rng, None).unwrap();
        assert_eq!(logliks, vec![f64::NEG_INFINITY, f64::NEG_INFINITY]);
    }

    #[test]
    fn censored_loglik_gives_mass_not_density_to_observations_on_a_bound() {
        let y = array![[0.0], [0.5]];
        let mu = array![[0.2], [0.5]];
        let se = array![[0.4], [0.4]];
        let bounded = compute_single_loglik(&y.view(), &mu.view(), &se.view(), &array![[0.0, 1.0]]);
        let gaussian = compute_single_loglik(&y.view(), &mu.view(), &se.view(), &free(1));
        let mass = crate::normal_cdf::log_ndtr(-0.5);
        let density = -0.5 * ((2.0 * std::f64::consts::PI).ln() + 0.25) - 0.4f64.ln();
        let interior = -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.4f64.ln();
        assert!((bounded - (mass + interior)).abs() < 1e-12, "{bounded}");
        assert!(
            (gaussian - (density + interior)).abs() < 1e-12,
            "{gaussian}"
        );
    }

    #[test]
    fn subsample_loglik_model_scales_the_bounds_like_y() {
        let train_x = array![[0.0], [1.0], [0.5], [0.25], [0.75]];
        let train_y = array![[0.0], [0.9], [0.0], [0.3], [0.7]];
        let bounds = array![[0.0, 1.0]];
        let dir = tempfile::tempdir().unwrap();
        let model = EpistemicNearestNeighbors::new_with_storage(
            train_x.clone(),
            train_y.clone(),
            None,
            crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
            Some(bounds),
        )
        .unwrap();
        let paramss = vec![ENNParams::new(2, 1.0, 0.1).unwrap()];
        let via_model =
            subsample_loglik_model(&model, &paramss, 5, &mut StdRng::seed_from_u64(7), None)
                .unwrap()[0];

        let flags = PosteriorFlags::new()
            .with_exclude_nearest(true)
            .with_observation_noise(true);
        let post = PosteriorComputation::batch_posterior(&model, &train_x.view(), &paramss, &flags)
            .unwrap();
        let std = model.y_scale()[0];
        let mut manual = 0.0;
        for i in 0..5 {
            manual += censored_normal_logpdf(
                train_y[[i, 0]] / std,
                post.mu[[0, i, 0]] / std,
                post.se[[0, i, 0]] / std,
                0.0,
                1.0 / std,
            );
        }
        assert!(
            (via_model - manual).abs() < 1e-9,
            "model path must apply the censored density with y-scaled bounds: {via_model} vs {manual}"
        );
        let on_bound = (0..5).filter(|&i| train_y[[i, 0]] == 0.0).count();
        assert_eq!(
            on_bound, 2,
            "the fixture keeps two observations on the bound"
        );
    }
}
