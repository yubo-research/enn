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
fn top_hermite_values_are_orthonormal_under_the_rule() {
    for gh in [GaussHermite::shared(), GaussHermite::wide()] {
        let inner = |j: usize, k: usize| -> f64 {
            gh.top.iter().zip(&gh.log_w).map(|(h, lw)| h[j] * h[k] * lw.exp()).sum()
        };
        for (j, k, want) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, 0.0)] {
            assert!((inner(j, k) - want).abs() < 1e-9, "n={} <h{j}, h{k}> = {}", gh.z.len(), inner(j, k));
        }
        let low: f64 = gh.top.iter().zip(&gh.log_w).zip(&gh.z).map(|((h, lw), z)| h[1] * z.powi(3) * lw.exp()).sum();
        assert!(low.abs() < 1e-9, "top coefficient of a cubic must vanish: {low}");
    }
    assert_eq!(GaussHermite::wide().z.len(), NUM_WIDE);
}

#[test]
fn predictive_pmf_is_normalized_and_tends_to_plugin_when_certain() {
    let fam = Likelihood::Binomial { num_trials: 10 };
    let total: f64 = (0..=10).map(|y| predictive_log_pmf(&fam, y as f64, 0.4, 0.8).exp()).sum();
    assert!((total - 1.0).abs() < 1e-6, "sum {total}");
    let plug = fam.log_pmf(3.0, 0.4);
    assert!((predictive_log_pmf(&fam, 3.0, 0.4, 1e-9) - plug).abs() < 1e-9);
}

fn dense_log_pmf(fam: &Likelihood, y: f64, f: f64, s: f64) -> f64 {
    const NUM: usize = 50_001;
    let mode = integrand_mode(fam, y, f, s);
    let half = 12.0 * s;
    let h = 2.0 * half / (NUM - 1) as f64;
    let log_t: Vec<f64> = (0..NUM)
        .map(|i| {
            let g = mode - half + i as f64 * h;
            -0.5 * ((g - f) / s).powi(2) + fam.log_kernel(y, g)
        })
        .collect();
    let peak = log_t.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let sum: f64 = log_t.iter().map(|v| (v - peak).exp()).sum();
    fam.log_base(y) + peak + (sum * h).ln() - s.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
}

fn count_cases() -> Vec<(Likelihood, Vec<f64>)> {
    vec![
        (Likelihood::Poisson, vec![0.0, 1.0, 10.0, 100.0, 1000.0]),
        (Likelihood::bernoulli(), vec![0.0, 1.0]),
        (Likelihood::Binomial { num_trials: 1000 }, vec![0.0, 1.0, 500.0, 999.0, 1000.0]),
    ]
}

#[test]
fn predictive_pmf_matches_a_dense_integral_for_any_latent_se() {
    for (fam, ys) in count_cases() {
        for s in [0.1, 1.0, 3.0, 10.0, 30.0] {
            for f in [-13.8, -1.0, 0.0, 2.0] {
                for &y in &ys {
                    let want = dense_log_pmf(&fam, y, f, s);
                    if want < -600.0 {
                        continue;
                    }
                    let got = predictive_log_pmf(&fam, y, f, s);
                    assert!((got - want).abs() < 1e-6, "{fam:?} y={y} f={f} s={s}: {got} vs {want}");
                }
            }
        }
    }
}

#[test]
fn checked_rules_match_a_dense_integral_at_moderate_latent_se() {
    for (fam, ys) in count_cases() {
        for s in [0.5, 0.7, 1.5, 2.0] {
            for f in [-6.0, -2.0, -0.5, 1.0] {
                for &y in &ys {
                    let want = dense_log_pmf(&fam, y, f, s);
                    if want < -600.0 {
                        continue;
                    }
                    let got = predictive_log_pmf(&fam, y, f, s);
                    assert!((got - want).abs() < 1e-6, "{fam:?} y={y} f={f} s={s}: {got} vs {want}");
                }
            }
        }
    }
}

#[test]
fn large_latent_se_reproduces_the_reported_poisson_case() {
    let fam = Likelihood::Poisson;
    let (f, s) = (-13.817, 9.992);
    let p = |y: f64| predictive_log_pmf(&fam, y, f, s).exp();
    assert!((p(1.0) / 1.67e-2 - 1.0).abs() < 0.02, "P(1) = {}", p(1.0));
    assert!((p(1000.0) / 4.6e-6 - 1.0).abs() < 0.05, "P(1000) = {}", p(1000.0));
    let total: f64 = (0..=10).map(|y| predictive_log_pmf(&Likelihood::Binomial { num_trials: 10 }, y as f64, -3.0, 10.0).exp()).sum();
    assert!((total - 1.0).abs() < 1e-6, "sum {total}");
}

#[test]
fn integrand_mode_zeroes_the_gradient() {
    for (fam, ys) in count_cases() {
        for s in [0.01, 1.0, 30.0] {
            for &y in &ys {
                let f = -5.0;
                let m = integrand_mode(&fam, y, f, s);
                let grad = -(m - f) / (s * s) + y - fam.mean(m);
                let scale = 1.0 / (s * s) + fam.variance(m);
                assert!(grad.abs() <= 1e-5 * scale, "{fam:?} y={y} s={s}: grad {grad}");
            }
        }
    }
}

#[test]
fn boundary_rules_match_a_dense_integral_down_to_their_gates() {
    let cases = [
        (Likelihood::Poisson, 0.0),
        (Likelihood::bernoulli(), 0.0),
        (Likelihood::bernoulli(), 1.0),
        (Likelihood::Binomial { num_trials: 10 }, 0.0),
        (Likelihood::Binomial { num_trials: 10 }, 10.0),
        (Likelihood::Binomial { num_trials: 1000 }, 1000.0),
    ];
    let mut used = 0;
    for (fam, y) in cases {
        for s in [1.0, 3.0, 30.0] {
            for k in [-4, -2, 0, 2, 4, 6] {
                let f = (if y == 0.0 { 1.0 } else { -1.0 }) * k as f64 * s / 4.0;
                let Some(log_int) = boundary_log_integral(&fam, y, f, s) else { continue };
                used += 1;
                let want = dense_log_pmf(&fam, y, f, s);
                let got = fam.log_base(y) + log_int;
                assert!((got - want).abs() < 1e-6, "{fam:?} y={y} f={f} s={s}: {got} vs {want}");
            }
        }
    }
    assert!(used > 50, "only {used} cases reached the boundary rules");
}
