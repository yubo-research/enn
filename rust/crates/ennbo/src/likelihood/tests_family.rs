use super::*;

const COUNTS: [Likelihood; 3] = [
    Likelihood::Binomial { num_trials: 1 },
    Likelihood::Binomial { num_trials: 10 },
    Likelihood::Poisson,
];

#[test]
fn ln_gamma_matches_log_factorials_and_half_integer() {
    let mut ln_fact = 0.0_f64;
    for n in 1..=170 {
        ln_fact += (n as f64).ln();
        let got = ln_gamma(n as f64 + 1.0);
        assert!((got - ln_fact).abs() < 1e-10 * ln_fact.max(1.0), "n={n}");
    }
    assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-13);
    assert!(ln_gamma(1.0).abs() < 1e-13 && ln_gamma(2.0).abs() < 1e-13);
}

#[test]
fn count_pmf_sums_to_one_and_mean_variance_match_moments() {
    for fam in COUNTS {
        for f in [-4.0, -0.3, 0.0, 1.7, 3.4] {
            let top = if fam.support().1.is_finite() { fam.support().1 as usize } else { 400 };
            let p: Vec<f64> = (0..=top).map(|y| fam.log_pmf(y as f64, f).exp()).collect();
            let total: f64 = p.iter().sum();
            let m: f64 = p.iter().enumerate().map(|(y, q)| y as f64 * q).sum();
            let v: f64 = p.iter().enumerate().map(|(y, q)| (y as f64 - m).powi(2) * q).sum();
            assert!((total - 1.0).abs() < 1e-10, "{fam:?} f={f}: sum {total}");
            assert!((m - fam.mean(f)).abs() < 1e-9, "{fam:?} f={f}: mean");
            assert!((v - fam.variance(f)).abs() < 1e-8, "{fam:?} f={f}: variance");
        }
    }
}

#[test]
fn link_inverts_mean_and_closed_forms_use_identity() {
    for fam in COUNTS {
        for f in [-5.0, -1.0, 0.0, 0.5, 2.5] {
            assert!((fam.link(fam.mean(f)) - f).abs() < 1e-7, "{fam:?} f={f}");
        }
        assert!(fam.link(0.0).is_finite() && fam.link(-1.0).is_finite());
    }
    let c = Likelihood::censored(0.0, 1.0).unwrap();
    assert_eq!(Likelihood::Gaussian.link(3.5), 3.5);
    assert_eq!(Likelihood::Gaussian.mean(-7.0), -7.0);
    assert_eq!(c.mean(1.4), 1.0);
    assert_eq!(c.mean(-0.2), 0.0);
    assert_eq!(c.variance(0.3), 1.0);
}

#[test]
fn extreme_latent_values_stay_finite() {
    for fam in COUNTS {
        for f in [-1e3, 1e3] {
            assert!(fam.mean(f).is_finite() && fam.variance(f).is_finite());
        }
    }
    assert!(Likelihood::bernoulli().log_pmf(1.0, 800.0).abs() < 1e-12);
    assert!(Likelihood::bernoulli().log_pmf(0.0, -800.0).abs() < 1e-12);
}

#[test]
fn from_name_parses_supported_families_and_rejects_others() {
    assert_eq!(Likelihood::from_name("Gaussian", None).unwrap(), Likelihood::Gaussian);
    assert_eq!(Likelihood::from_name("bernoulli", None).unwrap(), Likelihood::bernoulli());
    assert_eq!(
        Likelihood::from_name("binomial", Some(10)).unwrap(),
        Likelihood::Binomial { num_trials: 10 }
    );
    assert_eq!(Likelihood::from_name("poisson", None).unwrap(), Likelihood::Poisson);
    for (name, n) in [
        ("binomial", None),
        ("binomial", Some(0)),
        ("poisson", Some(3)),
        ("bernoulli", Some(2)),
        ("gaussian", Some(1)),
        ("gamma", None),
        ("censored", None),
    ] {
        assert!(Likelihood::from_name(name, n).is_err(), "{name} {n:?}");
    }
}

#[test]
fn parts_round_trip_every_family_and_from_parts_rejects_stray_fields() {
    for fam in [
        Likelihood::Gaussian,
        Likelihood::censored(0.0, f64::INFINITY).unwrap(),
        Likelihood::censored(f64::NEG_INFINITY, 2.0).unwrap(),
        Likelihood::Binomial { num_trials: 1 },
        Likelihood::Binomial { num_trials: 7 },
        Likelihood::Poisson,
    ] {
        let (name, n, lo, hi) = fam.parts();
        assert_eq!(Likelihood::from_parts(name, n, lo, hi).unwrap(), fam, "{name}");
    }
    assert_eq!(
        Likelihood::from_parts("Censored", None, Some(0.0), None).unwrap(),
        Likelihood::censored(0.0, f64::INFINITY).unwrap()
    );
    for (name, n, lo, hi) in [
        ("gaussian", None, Some(0.0), None),
        ("poisson", None, None, Some(1.0)),
        ("binomial", Some(3), Some(0.0), None),
        ("censored", Some(2), Some(0.0), None),
        ("censored", None, Some(1.0), Some(0.0)),
    ] {
        assert!(Likelihood::from_parts(name, n, lo, hi).is_err(), "{name} {n:?} {lo:?} {hi:?}");
    }
}

#[test]
fn censored_validation_requires_ordered_bounds_with_one_open_side_at_most() {
    assert!(Likelihood::censored(0.0, 1.0).is_ok());
    assert!(Likelihood::censored(0.0, f64::INFINITY).is_ok());
    assert!(Likelihood::censored(f64::NEG_INFINITY, 2.0).is_ok());
    for (lo, hi) in [
        (1.0, 0.0),
        (0.5, 0.5),
        (f64::NAN, 1.0),
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (0.0, f64::NEG_INFINITY),
    ] {
        assert!(Likelihood::censored(lo, hi).is_err(), "[{lo}, {hi}]");
    }
}

#[test]
fn check_y_enforces_support() {
    let bin = Likelihood::Binomial { num_trials: 10 };
    assert!(bin.check_y(0.0).is_ok() && bin.check_y(10.0).is_ok());
    for y in [-1.0, 0.5, 11.0, f64::NAN, f64::INFINITY] {
        assert!(bin.check_y(y).is_err(), "binomial y={y}");
    }
    assert!(Likelihood::Poisson.check_y(1e6).is_ok());
    assert!(Likelihood::Poisson.check_y(2.5).is_err());
    let c = Likelihood::censored(0.0, 1.0).unwrap();
    assert!(c.check_y(0.0).is_ok() && c.check_y(0.37).is_ok() && c.check_y(1.0).is_ok());
    assert!(c.check_y(-1e-12).is_err() && c.check_y(1.0 + 1e-12).is_err());
    assert!(Likelihood::Gaussian.check_y(-1e300).is_ok());
    assert!(Likelihood::Gaussian.check_y(f64::NAN).is_err());
}

#[test]
fn records_round_trip_through_json_safe_form() {
    for fam in [
        Likelihood::Gaussian,
        Likelihood::censored(0.0, f64::INFINITY).unwrap(),
        Likelihood::censored(-1.0, 2.0).unwrap(),
        Likelihood::Binomial { num_trials: 7 },
        Likelihood::Poisson,
    ] {
        let text = toml::to_string(&Wrap { f: fam }).unwrap();
        let back: Wrap = toml::from_str(&text).unwrap();
        assert_eq!(back.f, fam, "{text}");
    }
    let bad = FamilyRecord::Censored { lo: None, hi: None };
    assert!(Likelihood::try_from(bad).is_err());
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Wrap {
    f: Likelihood,
}

#[test]
fn resolve_and_check_rows_validate_length_and_support() {
    assert_eq!(resolve_families(None, 2).unwrap(), vec![Likelihood::Gaussian; 2]);
    assert!(resolve_families(Some(vec![Likelihood::Poisson]), 2).is_err());
    let fams = vec![Likelihood::Poisson, Likelihood::censored(0.0, 1.0).unwrap()];
    assert!(check_rows(&fams, ndarray::array![[3.0, 0.5]].view()).is_ok());
    assert!(check_rows(&fams, ndarray::array![[3.5, 0.5]].view()).is_err());
    assert!(check_rows(&fams, ndarray::array![[3.0, 1.5]].view()).is_err());
    assert!(check_rows(&fams, ndarray::array![[3.0]].view()).is_err());
}
