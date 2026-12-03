use super::draw_compute::draw_from_internals;
use super::light::compute_posterior_light;
use super::*;
use crate::error::EPS_VAR;
use crate::params::{ENNParams, PosteriorFlags};
use ndarray::{array, Array2};

fn ref_stats(d: &[f64], y: &[f64], epi: f64, ale: f64, tau: f64) -> (f64, f64) {
    let w: Vec<f64> = d.iter().map(|&d| 1.0 / (EPS_VAR + epi * d + ale)).collect();
    let denom = tau + w.iter().sum::<f64>();
    let mu = w.iter().zip(y).map(|(w, y)| w * y).sum::<f64>() / denom;
    (mu, 1.0 / denom.sqrt())
}

fn stats(tau: f64, scale: f64) -> (f64, f64, f64, f64) {
    let dist2s = array![[0.1, 0.2, 0.4]];
    let y = array![[1.0], [2.0], [4.0]];
    let params = ENNParams::new(3, 1.5, 0.2).unwrap().with_tau(tau).unwrap();
    let ys = array![scale];
    let s =
        compute_weighted_stats_impl(&dist2s.view(), &y.view(), None, &params, &ys.view())
            .unwrap();
    (
        s.mu[[0, 0]],
        s.se_epi[[0, 0]],
        s.w_normalized.sum(),
        s.l2[[0, 0]],
    )
}

#[test]
fn tau_matches_reference_formula() {
    for tau in [0.0, 0.01, 0.3, 1.0, 10.0, 1000.0] {
        let (mu, se, _, _) = stats(tau, 1.0);
        let (rmu, rse) = ref_stats(&[0.1, 0.2, 0.4], &[1.0, 2.0, 4.0], 1.5, 0.2, tau);
        assert!((mu - rmu).abs() < 1e-12 * rmu.abs().max(1.0), "tau={tau}");
        assert!((se - rse).abs() < 1e-12 * rse, "tau={tau}");
    }
}

#[test]
fn tau_with_neighbor_yvar_matches_reference() {
    let dist2s = array![[0.25, 1.0]];
    let y = array![[3.0], [-1.0]];
    let yvar = array![[0.4], [1.6]];
    let params = ENNParams::new(2, 0.5, 0.1).unwrap().with_tau(2.0).unwrap();
    let scale = 3.0;
    let ys = array![scale];
    let s = compute_weighted_stats_impl(
        &dist2s.view(),
        &y.view(),
        Some(yvar.view()),
        &params,
        &ys.view(),
    )
    .unwrap();
    let scale_sq = scale * scale;
    let w: Vec<f64> = [0.25, 1.0]
        .into_iter()
        .zip([0.4, 1.6])
        .map(|(d, yv)| 1.0 / (EPS_VAR + 0.5 * d + 0.1 + yv / scale_sq))
        .collect();
    let denom = 2.0 + w.iter().sum::<f64>();
    let mu = (w[0] * 3.0 - w[1]) / denom;
    let se = scale / denom.sqrt();
    assert!((s.mu[[0, 0]] - mu).abs() < 1e-12);
    assert!((s.se_epi[[0, 0]] - se).abs() < 1e-12);
}

#[test]
fn tau_zero_weight_sum_is_one() {
    let (mu, se, wsum, _) = stats(0.0, 1.0);
    assert!((wsum - 1.0).abs() < 1e-12);
    let (rmu, rse) = ref_stats(&[0.1, 0.2, 0.4], &[1.0, 2.0, 4.0], 1.5, 0.2, 0.0);
    assert!((mu - rmu).abs() < 1e-12);
    assert!((se - rse).abs() < 1e-12);
}

#[test]
fn tau_shrinks_positive_mean_and_se_toward_zero() {
    let mut prev_mu = f64::INFINITY;
    let mut prev_se = f64::INFINITY;
    for tau in [0.0, 0.01, 0.1, 1.0, 10.0, 100.0] {
        let (mu, se, wsum, _) = stats(tau, 1.0);
        assert!(mu > 0.0 && mu < prev_mu, "mu must shrink toward 0");
        assert!(se < prev_se, "se must decrease as prior precision grows");
        assert!(wsum <= 1.0 + 1e-12);
        prev_mu = mu;
        prev_se = se;
    }
}

#[test]
fn tau_large_limit_is_zero_mean_prior() {
    let tau = 1e6;
    let (mu, se, wsum, l2) = stats(tau, 2.0);
    assert!(mu.abs() < 1e-3);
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
    let ys = array![1.0, 2.0];
    {
        let s = compute_weighted_stats_impl(&dist2s.view(), &y.view(), None, &params, &ys.view())
            .unwrap();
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
        assert!((mu - &full.mu).mapv(f64::abs).iter().all(|&d| d < 1e-12));
        assert!((se - &full.se).mapv(f64::abs).iter().all(|&d| d < 1e-12));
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
fn tau_empty_model_is_the_zero_mean_prior() {
    let model = crate::test_helpers::test_model(
        Array2::<f64>::zeros((0, 2)),
        Array2::<f64>::zeros((0, 1)),
        None,
        false,
    );
    let q = array![[0.2, 0.4], [1.0, 0.0]];
    let flags = PosteriorFlags::new();
    let zero = ENNParams::new(3, 1.0, 0.0).unwrap();
    let at_zero = model.posterior(&q.view(), &zero, &flags).unwrap();
    assert!(at_zero.latent_mean().iter().all(|&v| v == 0.0));
    assert!(at_zero.latent_se(crate::likelihood::Uncertainty::Total).iter().all(|&v| v == 1.0));
    let tau = 4.0;
    let prior = zero.with_tau(tau).unwrap();
    let at_tau = model.posterior(&q.view(), &prior, &flags).unwrap();
    assert!(at_tau.latent_mean().iter().all(|&v| v == 0.0));
    let expected = 1.0 / tau.sqrt();
    assert!(at_tau.latent_se(crate::likelihood::Uncertainty::Total).iter().all(|&v| (v - expected).abs() < 1e-12));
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
fn tau_conditional_posterior_shrinks_toward_zero() {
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
            &array![[3.2]].view(),
            &p,
            &PosteriorFlags::new(),
        )
        .unwrap()
        .mu[[0, 0]]
    };
    let at_zero = mu(0.0);
    let at_five = mu(5.0);
    assert!(at_zero > 0.0);
    assert!(at_five.abs() < at_zero.abs());
}

#[test]
fn tau_scales_with_y_and_does_not_follow_a_shift() {
    let n = 24;
    let x = Array2::from_shape_fn((n, 2), |(i, j)| i as f64 * 0.1 + j as f64 * 0.03);
    let y = Array2::from_shape_fn((n, 1), |(i, _)| ((i * 7) % 11) as f64 * 0.3 + 1.0);
    let m1 = crate::test_helpers::test_model(x.clone(), y.clone(), None, false);
    let m_scale = crate::test_helpers::test_model(x.clone(), y.mapv(|v| 4.0 * v), None, false);
    let m_shift = crate::test_helpers::test_model(x.clone(), y.mapv(|v| v + 50.0), None, false);
    let q = Array2::from_shape_fn((5, 2), |(i, j)| 0.2 * i as f64 + 0.1 * j as f64);
    let flags = PosteriorFlags::new();
    let p = ENNParams::new(4, 1.0, 0.1).unwrap().with_tau(5.0).unwrap();
    let base = compute_posterior_internals(&m1, &q.view(), &p, &flags).unwrap();
    let scaled = compute_posterior_internals(&m_scale, &q.view(), &p, &flags).unwrap();
    let shifted = compute_posterior_internals(&m_shift, &q.view(), &p, &flags).unwrap();
    assert!((base.mu.mapv(|v| 4.0 * v) - &scaled.mu)
        .mapv(f64::abs)
        .iter()
        .all(|&d| d < 1e-8));
    assert!((base.se.mapv(|v| 4.0 * v) - &scaled.se)
        .mapv(f64::abs)
        .iter()
        .all(|&d| d < 1e-8));
    let shift_gap = (shifted.mu.clone() - &base.mu.mapv(|v| v + 50.0))
        .mapv(f64::abs)
        .iter()
        .cloned()
        .fold(0.0_f64, f64::max);
    assert!(
        shift_gap > 1.0,
        "zero-mean prior must not track a shift of y"
    );
}
