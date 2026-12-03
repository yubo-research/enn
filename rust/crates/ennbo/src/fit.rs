use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::seq::index::sample;
use rand::RngExt;

use crate::error::ENNError;
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNParams, PosteriorFlags};
use crate::traits::PosteriorComputation;
use crate::distribution::ENNDistribution;
use crate::likelihood::Uncertainty;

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

fn finite_or_neg_inf(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        f64::NEG_INFINITY
    }
}

fn entry_loglik(post: &ENNDistribution, y: &ArrayView2<f64>) -> Result<f64, ENNError> {
    let s = post.latent_se(Uncertainty::Total);
    if !post.latent_mean().iter().all(|v| v.is_finite()) || !s.iter().all(|&v| v.is_finite() && v > 0.0) {
        return Ok(f64::NEG_INFINITY);
    }
    let lp = post.log_prob(&y.into_dyn())?;
    Ok(finite_or_neg_inf(lp.sum()))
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

    let flags = PosteriorFlags::new().with_exclude_nearest(true);
    let post = PosteriorComputation::batch_posterior(model, &x_sel.view(), paramss, &flags)?;

    let num_params = paramss.len();
    let expected_shape = vec![num_params, p_actual, num_metrics];
    if post.shape() != expected_shape.as_slice() {
        return Err(ENNError::InvalidShape {
            expected: expected_shape,
            got: post.shape().to_vec(),
        });
    }

    let y_std_computed: Array1<f64> = if let Some(ys) = y_std {
        ys.to_owned()
    } else {
        y.std_axis(Axis(0), 0.0)
    };
    let y_std_safe: Vec<f64> = post
        .families()
        .iter()
        .zip(y_std_computed.iter())
        .map(|(fam, &v)| {
            if fam.standardizes_y() && v.is_finite() && v > 0.0 {
                v
            } else {
                1.0
            }
        })
        .collect();
    let mut y_scaled = y_sel.clone();
    for mut row in y_scaled.rows_mut() {
        for (v, s) in row.iter_mut().zip(&y_std_safe) {
            *v /= s;
        }
    }

    let mut logliks = Vec::with_capacity(num_params);
    for pi in 0..num_params {
        let entry = post.batch_entry(pi).rescaled_closed_form(&y_std_safe);
        logliks.push(entry_loglik(&entry, &y_scaled.view())?);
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

    fn dist(mu: Array2<f64>, se: Array2<f64>, fam: crate::likelihood::Likelihood) -> ENNDistribution {
        let zeros = ndarray::ArrayD::zeros(mu.shape());
        ENNDistribution::new(vec![fam], mu.into_dyn(), se.into_dyn(), zeros, None).unwrap()
    }

    fn gaussian_ll(y: Array2<f64>, mu: Array2<f64>, se: Array2<f64>) -> f64 {
        entry_loglik(&dist(mu, se, crate::likelihood::Likelihood::Gaussian), &y.view()).unwrap()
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
    fn test_entry_loglik_gaussian_term_golden() {
        let y_scaled = array![[1.0]];
        let mu_i = array![[0.0]];
        let se_i = array![[1.0]];
        let ll = gaussian_ll(y_scaled, mu_i, se_i);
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
    fn test_entry_loglik_nonfinite_and_nonpositive_se() {
        let y = array![[1.0]];
        let mu_bad = array![[f64::NAN]];
        let se_ok = array![[1.0]];
        assert_eq!(gaussian_ll(y.clone(), mu_bad, se_ok), f64::NEG_INFINITY);

        let mu_ok = array![[1.0]];
        let se_bad = array![[0.0]];
        assert_eq!(gaussian_ll(y, mu_ok, se_bad), f64::NEG_INFINITY);
    }

    #[test]
    fn test_entry_loglik_overflow_sum_is_neg_infinity() {
        let y = array![[1e308]];
        let mu = array![[-1e308]];
        let se = array![[1e-308]];
        assert_eq!(gaussian_ll(y, mu, se), f64::NEG_INFINITY);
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
        let fam = crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap();
        let bounded = entry_loglik(&dist(mu.clone(), se.clone(), fam), &y.view()).unwrap();
        let gaussian = gaussian_ll(y, mu, se);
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
        let fam = crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let model = EpistemicNearestNeighbors::new_with_storage(
            train_x.clone(),
            train_y.clone(),
            None,
            crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
            Some(vec![fam]),
        )
        .unwrap();
        let paramss = vec![ENNParams::new(2, 1.0, 0.1).unwrap()];
        let via_model =
            subsample_loglik_model(&model, &paramss, 5, &mut StdRng::seed_from_u64(7), None)
                .unwrap()[0];

        let flags = PosteriorFlags::new().with_exclude_nearest(true);
        let post = PosteriorComputation::batch_posterior(&model, &train_x.view(), &paramss, &flags)
            .unwrap();
        let (mu, se) = (post.latent_mean(), post.latent_se(Uncertainty::Total));
        let std = model.y_scale()[0];
        let mut manual = 0.0;
        for i in 0..5 {
            manual += crate::likelihood::censored_normal_logpdf(
                train_y[[i, 0]] / std,
                mu[[0, i, 0]] / std,
                se[[0, i, 0]] / std,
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
