use super::*;

#[test]
fn gauss_hermite_integrates_normal_moments_exactly() {
    let gh = GaussHermite::shared();
    assert_eq!(gh.z.len(), NUM_GAUSS_HERMITE);
    let moment = |p: i32| -> f64 { gh.z.iter().zip(&gh.log_w).map(|(z, lw)| z.powi(p) * lw.exp()).sum() };
    let expected = [1.0, 0.0, 1.0, 0.0, 3.0, 0.0, 15.0, 0.0, 105.0];
    for (p, e) in expected.iter().enumerate() {
        assert!((moment(p as i32) - e).abs() < 1e-9, "moment {p}");
    }
    let even = GaussHermite::new(4);
    let total: f64 = even.log_w.iter().map(|lw| lw.exp()).sum();
    assert!((total - 1.0).abs() < 1e-12);
}

#[test]
fn newton_mode_zeroes_the_gradient_in_a_few_iterations() {
    let cases = [
        (Likelihood::bernoulli(), 7.3, 6.9),
        (Likelihood::Binomial { num_trials: 10 }, 4.0, 0.0),
        (Likelihood::Binomial { num_trials: 10 }, 4.0, 40.0),
        (Likelihood::Poisson, 9.0, 0.0),
        (Likelihood::Poisson, 2.5, 75.0),
    ];
    for (fam, w_sum, wy) in cases {
        let (tau, f0) = (0.3, fam.link(1.0));
        let mode = solve_latent(
            &fam,
            w_sum,
            wy,
            LatentPrior {
                precision: tau,
                centre: f0,
            },
        );
        let grad = -tau * (mode.f - f0) + wy - w_sum * fam.mean(mode.f);
        assert!(grad.abs() < 1e-6, "{fam:?} wy={wy}: grad {grad}");
        assert!(mode.iters <= 10, "{fam:?} wy={wy}: {} iterations", mode.iters);
        let expect_s = 1.0 / (tau + w_sum * fam.variance(mode.f)).sqrt();
        assert!((mode.s - expect_s).abs() < 1e-12);
    }
}

#[test]
fn gaussian_member_reproduces_the_closed_form_enn_posterior() {
    let (w_sum, wy, tau) = (3.5, 2.1, 0.4);
    let mode = solve_latent(
        &Likelihood::Gaussian,
        w_sum,
        wy,
        LatentPrior {
            precision: tau,
            centre: 0.0,
        },
    );
    assert!((mode.f - wy / (tau + w_sum)).abs() < 1e-12);
    assert!((mode.s - (1.0 / (tau + w_sum)).sqrt()).abs() < 1e-12);
    assert!(mode.iters <= 2);
}

#[test]
fn no_neighbors_returns_the_prior_and_strong_prior_pins_the_mode() {
    for fam in [Likelihood::bernoulli(), Likelihood::Poisson] {
        let mode = solve_latent(
            &fam,
            0.0,
            0.0,
            LatentPrior {
                precision: 0.3,
                centre: -1.2,
            },
        );
        assert!((mode.f + 1.2).abs() < 1e-9);
        assert!((mode.s - 1.0 / 0.3f64.sqrt()).abs() < 1e-12);
    }
    let pinned = solve_latent(
        &Likelihood::Poisson,
        10.0,
        200.0,
        LatentPrior {
            precision: 1e8,
            centre: 0.7,
        },
    );
    assert!((pinned.f - 0.7).abs() < 1e-5);
}

#[test]
fn predictive_pmf_is_normalized_and_tends_to_plugin_when_certain() {
    let fam = Likelihood::Binomial { num_trials: 10 };
    let total: f64 = (0..=10).map(|y| predictive_log_pmf(&fam, y as f64, 0.4, 0.8).exp()).sum();
    assert!((total - 1.0).abs() < 1e-6, "sum {total}");
    let plug = fam.log_pmf(3.0, 0.4);
    assert!((predictive_log_pmf(&fam, 3.0, 0.4, 1e-9) - plug).abs() < 1e-9);
}

#[test]
fn count_weight_is_a_pseudo_count_with_temperature() {
    assert!((count_weight(2.0, 1.0, 0.0) - 1.0).abs() < 1e-15);
    assert!((count_weight(2.0, 1.0, 1.5) - 0.25).abs() < 1e-15);
    assert!((count_weight(2.0, 0.5, 0.0) - 2.0).abs() < 1e-15);
    assert!(count_weight(0.0, 0.0, 0.0).is_finite());
}
