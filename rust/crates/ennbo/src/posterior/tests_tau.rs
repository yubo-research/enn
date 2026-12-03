use super::draw_compute::draw_from_internals;
use super::light::compute_posterior_light;
use super::*;
use crate::error::EPS_VAR;
use crate::params::{ENNParams, PosteriorFlags, MIN_PRIOR_PRECISION};
use ndarray::{array, Array2};

const CENTRE: f64 = 0.5;

/// mu = (sum w y + t c) / (t + sum w), se = 1 / sqrt(t + sum w), with t = max(tau, MIN_PRIOR_PRECISION).
fn ref_stats(d: &[f64], y: &[f64], epi: f64, ale: f64, tau: f64) -> (f64, f64) {
    let t = tau.max(MIN_PRIOR_PRECISION);
    let w: Vec<f64> = d.iter().map(|&d| 1.0 / (EPS_VAR + epi * d + ale)).collect();
    let denom = t + w.iter().sum::<f64>();
    let mu = (w.iter().zip(y).map(|(w, y)| w * y).sum::<f64>() + t * CENTRE) / denom;
    (mu, 1.0 / denom.sqrt())
}

fn stats(tau: f64, scale: f64) -> (f64, f64, f64, f64) {
    let dist2s = array![[0.1, 0.2, 0.4]];
    let y = array![[1.0], [2.0], [4.0]];
    let params = ENNParams::new(3, 1.5, 0.2).unwrap().with_tau(tau).unwrap();
    let prior = Prior::new(&params, array![CENTRE], array![scale]);
    let s = compute_weighted_stats_impl(&dist2s.view(), &y.view(), None, &params, &prior).unwrap();
    (
        s.mu[[0, 0]],
        s.se_epi[[0, 0]],
        s.w_normalized.sum(),
        s.l2[[0, 0]],
    )
}

#[test]
fn tau_matches_reference_formula() {
    for tau in [0.0, 0.003, 0.01, 0.3, 1.0, 10.0, 1000.0] {
        let (mu, se, _, _) = stats(tau, 1.0);
        let (rmu, rse) = ref_stats(&[0.1, 0.2, 0.4], &[1.0, 2.0, 4.0], 1.5, 0.2, tau);
        assert!((mu - rmu).abs() < 1e-12 * rmu.abs().max(1.0), "tau={tau}");
        assert!((se - rse).abs() < 1e-12 * rse, "tau={tau}");
    }
}

#[test]
fn tau_below_the_floor_is_the_floor() {
    let floor = stats(MIN_PRIOR_PRECISION, 1.0);
    assert_eq!(stats(0.0, 1.0), floor);
    assert_eq!(stats(0.003, 1.0), floor);
    assert_ne!(stats(0.03, 1.0), floor);
}

#[test]
fn tau_with_neighbor_yvar_matches_reference() {
    let dist2s = array![[0.25, 1.0]];
    let y = array![[3.0], [-1.0]];
    let yvar = array![[0.4], [1.6]];
    let params = ENNParams::new(2, 0.5, 0.1).unwrap().with_tau(2.0).unwrap();
    let scale = 3.0;
    let prior = Prior::new(&params, array![CENTRE], array![scale]);
    let s = compute_weighted_stats_impl(
        &dist2s.view(),
        &y.view(),
        Some(yvar.view()),
        &params,
        &prior,
    )
    .unwrap();
    let scale_sq = scale * scale;
    let w: Vec<f64> = [0.25, 1.0]
        .into_iter()
        .zip([0.4, 1.6])
        .map(|(d, yv)| 1.0 / (EPS_VAR + 0.5 * d + 0.1 + yv / scale_sq))
        .collect();
    let denom = 2.0 + w.iter().sum::<f64>();
    let mu = (w[0] * 3.0 - w[1] + 2.0 * CENTRE) / denom;
    let se = scale / denom.sqrt();
    assert!((s.mu[[0, 0]] - mu).abs() < 1e-12);
    assert!((s.se_epi[[0, 0]] - se).abs() < 1e-12);
}

#[test]
fn neighbour_weights_and_prior_weight_sum_to_one() {
    for tau in [0.0, 0.3, 30.0] {
        let (_, se, wsum, _) = stats(tau, 1.0);
        let prior_weight = tau.max(MIN_PRIOR_PRECISION) * se * se;
        assert!((wsum + prior_weight - 1.0).abs() < 1e-12, "tau={tau}");
    }
}

#[test]
fn tau_shrinks_mean_and_se_toward_the_prior() {
    let mut prev_gap = f64::INFINITY;
    let mut prev_se = f64::INFINITY;
    for tau in [0.0, 0.03, 0.1, 1.0, 10.0, 100.0] {
        let (mu, se, wsum, _) = stats(tau, 1.0);
        let gap = mu - CENTRE;
        assert!(
            gap > 0.0 && gap < prev_gap,
            "mu must shrink toward the centre"
        );
        assert!(se < prev_se, "se must decrease as prior precision grows");
        assert!(wsum <= 1.0 + 1e-12);
        prev_gap = gap;
        prev_se = se;
    }
}

#[test]
fn tau_large_limit_is_the_prior() {
    let tau = 1e6;
    let (mu, se, wsum, l2) = stats(tau, 2.0);
    assert!((mu - CENTRE).abs() < 1e-3);
    assert!((se - 2.0 / tau.sqrt()).abs() < 1e-3 * se);
    assert!(wsum < 1e-3 && l2 < 1e-3);
}

#[test]
fn tau_weights_match_mu_denominator_and_l2() {
    let (mu, _, wsum, l2) = stats(0.7, 1.0);
    let w: Vec<f64> = [0.1, 0.2, 0.4]
        .iter()
        .map(|d| 1.0 / (EPS_VAR + 1.5 * d + 0.2))
        .collect();
    let denom = 0.7 + w.iter().sum::<f64>();
    assert!((wsum - w.iter().sum::<f64>() / denom).abs() < 1e-12);
    let l2_ref = w.iter().map(|w| (w / denom).powi(2)).sum::<f64>().sqrt();
    assert!((l2 - l2_ref).abs() < 1e-12);
    assert!(mu > 0.0);
}

#[test]
fn tau_se_scales_with_y_scale() {
    let (_, se1, _, _) = stats(0.5, 1.0);
    let (_, se3, _, _) = stats(0.5, 3.0);
    assert!((se3 - 3.0 * se1).abs() < 1e-12);
}

#[test]
fn tau_multi_metric_stats_are_finite_with_aleatoric() {
    let dist2s = array![[0.1, 0.2], [0.3, 0.4]];
    let y = array![[1.0, -1.0], [2.0, 0.5], [3.0, 1.0], [0.0, 2.0]];
    let params = ENNParams::new(2, 1.0, 0.3).unwrap().with_tau(0.5).unwrap();
    let prior = Prior::new(&params, array![0.3, -0.2], array![1.0, 2.0]);
    {
        let s =
            compute_weighted_stats_impl(&dist2s.view(), &y.view(), None, &params, &prior).unwrap();
        assert!(s.mu.iter().chain(s.se.iter()).all(|v| v.is_finite()));
        assert!(s.se.iter().all(|&v| v > 0.0));
        assert!(s.se_ale.iter().all(|&v| v >= 0.0));
        assert!(s.se_ale.iter().all(|&v| v > 0.0), "aleatoric se is always computed");
    }
}

#[test]
fn tau_light_path_matches_full_path() {
    let n = 24;
    let x = Array2::from_shape_fn((n, 3), |(i, j)| i as f64 * 0.1 + j as f64 * 0.02);
    let y = Array2::from_shape_fn((n, 2), |(i, j)| (i as f64 + 1.0) * (j as f64 + 1.0));
    let model = crate::test_helpers::test_model(x.clone(), y, None, false);
    let flags = PosteriorFlags::new();
    for tau in [0.0, 0.2, 5.0] {
        let p = ENNParams::new(4, 1.0, 0.1).unwrap().with_tau(tau).unwrap();
        let (mu, se, _, _, _) = compute_posterior_light(&model, &x.view(), &p, &flags).unwrap();
        let full = compute_posterior_internals(&model, &x.view(), &p, &flags).unwrap();
        assert_eq!(
            mu, full.mu,
            "tau={tau}: the light and full paths must agree bit for bit"
        );
        assert_eq!(se, full.se, "tau={tau}");
    }
}

#[test]
fn tau_batch_posterior_matches_individual() {
    let x = Array2::from_shape_fn((20, 2), |(i, j)| i as f64 * 0.05 + j as f64 * 0.1);
    let y = Array2::from_shape_fn((20, 1), |(i, _)| (i as f64).sin() + 2.0);
    let model = crate::test_helpers::test_model(x.clone(), y, None, false);
    let flags = PosteriorFlags::new();
    let paramss: Vec<ENNParams> = [0.0, 0.5, 20.0]
        .into_iter()
        .map(|t| ENNParams::new(5, 0.7, 0.1).unwrap().with_tau(t).unwrap())
        .collect();
    let batch = model.batch_posterior(&x.view(), &paramss, &flags).unwrap();
    for (i, p) in paramss.iter().enumerate() {
        let one = model.posterior(&x.view(), p, &flags).unwrap();
        for r in 0..x.nrows() {
            assert!((batch.latent_mean()[[i, r, 0]] - one.latent_mean()[[r, 0]]).abs() < 1e-12);
            assert!((batch.latent_se(crate::likelihood::Uncertainty::Total)[[i, r, 0]] - one.latent_se(crate::likelihood::Uncertainty::Total)[[r, 0]]).abs() < 1e-12);
        }
    }
}

#[test]
fn tau_empty_model_is_the_prior_at_zero() {
    let model = crate::test_helpers::test_model(
        Array2::<f64>::zeros((0, 2)),
        Array2::<f64>::zeros((0, 1)),
        None,
        false,
    );
    let q = array![[0.2, 0.4], [1.0, 0.0]];
    let flags = PosteriorFlags::new();
    for tau in [0.0, 4.0] {
        let params = ENNParams::new(3, 1.0, 0.0).unwrap().with_tau(tau).unwrap();
        let post = model.posterior(&q.view(), &params, &flags).unwrap();
        assert!(post.latent_mean().iter().all(|&v| v == 0.0));
        let expected = 1.0 / tau.max(MIN_PRIOR_PRECISION).sqrt();
        let se = post.latent_se(crate::likelihood::Uncertainty::Total);
        assert!(
            se.iter().all(|&v| (v - expected).abs() < 1e-12),
            "tau={tau}: {se:?}"
        );
    }
}

#[test]
fn tau_draws_follow_se() {
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[1.0], [1.5], [2.0]];
    let model = crate::test_helpers::test_model(x, y, None, false);
    let q = array![[0.4]];
    let p = ENNParams::new(3, 1.0, 0.0).unwrap().with_tau(2.0).unwrap();
    let internals =
        compute_posterior_internals(&model, &q.view(), &p, &PosteriorFlags::new()).unwrap();
    let seeds: Vec<i64> = (0..4000).collect();
    let draws = draw_from_internals(&model, &internals, &seeds).unwrap();
    let v: Vec<f64> = (0..seeds.len()).map(|s| draws[[s, 0, 0]]).collect();
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let sd = (v.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    assert!((mean - internals.mu[[0, 0]]).abs() < 0.05 * internals.se[[0, 0]] + 1e-3);
    assert!((sd / internals.se[[0, 0]] - 1.0).abs() < 0.08);
}

#[test]
fn tau_conditional_posterior_shrinks_toward_the_mean_of_training_and_whatif_rows() {
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[3.0], [3.5], [4.0]];
    let model = crate::test_helpers::test_model(x.clone(), y, None, false);
    let q = array![[0.5]];
    let mu = |tau: f64| {
        let p = ENNParams::new(3, 1.0, 0.1).unwrap().with_tau(tau).unwrap();
        compute_conditional_posterior_internals(
            &model,
            &q.view(),
            &array![[1.5]].view(),
            &array![[1.2]].view(),
            &p,
            &PosteriorFlags::new(),
        )
        .unwrap()
        .mu[[0, 0]]
    };
    let mean = (3.0 + 3.5 + 4.0 + 1.2) / 4.0;
    let (weak, strong) = (mu(0.0), mu(1e9));
    assert!((strong - mean).abs() < 1e-6, "{strong} vs {mean}");
    assert!((weak - mean).abs() > (mu(5.0) - mean).abs());
}

#[test]
fn the_posterior_mean_follows_a_shift_and_a_scale_of_y() {
    let n = 24;
    let x = Array2::from_shape_fn((n, 2), |(i, j)| i as f64 * 0.1 + j as f64 * 0.03);
    let y = Array2::from_shape_fn((n, 1), |(i, _)| ((i * 7) % 11) as f64 * 0.3 + 1.0);
    let m1 = crate::test_helpers::test_model(x.clone(), y.clone(), None, false);
    let m_scale = crate::test_helpers::test_model(x.clone(), y.mapv(|v| 4.0 * v), None, false);
    let m_shift = crate::test_helpers::test_model(x.clone(), y.mapv(|v| v + 50.0), None, false);
    let q = Array2::from_shape_fn((5, 2), |(i, j)| 0.2 * i as f64 + 0.1 * j as f64);
    let flags = PosteriorFlags::new();
    for tau in [0.0, 5.0] {
        let p = ENNParams::new(4, 1.0, 0.1).unwrap().with_tau(tau).unwrap();
        let base = compute_posterior_internals(&m1, &q.view(), &p, &flags).unwrap();
        let scaled = compute_posterior_internals(&m_scale, &q.view(), &p, &flags).unwrap();
        let shifted = compute_posterior_internals(&m_shift, &q.view(), &p, &flags).unwrap();
        let max_gap = |a: Array2<f64>, b: &Array2<f64>| {
            (a - b).mapv(f64::abs).fold(0.0_f64, |m, &v| m.max(v))
        };
        assert!(
            max_gap(base.mu.mapv(|v| 4.0 * v), &scaled.mu) < 1e-8,
            "tau={tau}"
        );
        assert!(
            max_gap(base.se.mapv(|v| 4.0 * v), &scaled.se) < 1e-8,
            "tau={tau}"
        );
        assert!(
            max_gap(base.mu.mapv(|v| v + 50.0), &shifted.mu) < 1e-9,
            "tau={tau}"
        );
        assert!(max_gap(base.se.clone(), &shifted.se) < 1e-12, "tau={tau}");
    }
}
