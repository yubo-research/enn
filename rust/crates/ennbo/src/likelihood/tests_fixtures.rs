//! Parity with the pre-change build (plan-enum.md §12). The fixtures in `fixtures/` were written
//! by the pre-change code; the data below is regenerated with the same seeds.
//! The pre-change Gaussian and Censored priors were centred at 0; they are now centred at the column mean c.
//! For tau >= MIN_PRIOR_PRECISION the weights are unchanged, so the new mean is the old mean plus
//! tau * c * (se_epi / y_scale)^2, and every function draw moves by the same amount (`prior_shift`).
use std::collections::HashMap;

use ndarray::{Array1, Array2, ArrayD, Axis};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::likelihood::{Likelihood, Uncertainty};
use crate::{ENNParams, EnnLayout, EpistemicNearestNeighbors, PosteriorFlags};

/// Count families now share the Gaussian neighbor weight `1 / (EPS_VAR + variance)`; the
/// fixtures were written when they floored the variance at `EPS_VAR` instead. That moves count
/// posteriors by about `EPS_VAR` (1e-9) relative, so they are compared at a matching tolerance.
const COUNT_WEIGHT_TOL: f64 = 1e-8;
/// The fixtures' `log_pmf` came from a fixed 15-node Gauss-Hermite rule. Where that rule is not
/// accurate enough, `log_prob` now integrates around the integrand's mode instead; for example,
/// Bernoulli element 0 (f = 2.272, s = 1.113, y = 0) is -2.0147546822 by a dense 2e6-point grid,
/// -2.0147546815 now and -2.0147546195 in the fixture. So `log_pmf` is compared more loosely.
const COUNT_QUADRATURE_TOL: f64 = 1e-7;

fn fixture(name: &str) -> HashMap<String, Vec<f64>> {
    let text = match name {
        "gaussian" => include_str!("fixtures/gaussian.txt"),
        "censored" => include_str!("fixtures/censored.txt"),
        "bernoulli" => include_str!("fixtures/bernoulli.txt"),
        "binomial10" => include_str!("fixtures/binomial10.txt"),
        _ => include_str!("fixtures/poisson.txt"),
    };
    text.lines()
        .map(|line| {
            let mut parts = line.split_whitespace();
            let key = parts.next().unwrap().to_string();
            (key, parts.map(|v| v.parse().unwrap()).collect())
        })
        .collect()
}

fn assert_close(name: &str, got: impl IntoIterator<Item = f64>, want: &[f64], tol: f64) {
    let got: Vec<f64> = got.into_iter().collect();
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol * w.abs().max(1.0), "{name}[{i}]: {g} vs {w}");
    }
}

fn uniform(rng: &mut StdRng, rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |_| rng.random::<f64>())
}

struct Built {
    model: EpistemicNearestNeighbors,
    q: Array2<f64>,
    _dir: tempfile::TempDir,
}

fn gaussian_model(censored: bool) -> Built {
    let mut rng = StdRng::seed_from_u64(11);
    let x = uniform(&mut rng, 60, 3);
    let y = Array2::from_shape_fn((60, 2), |(i, m)| {
        let s: f64 = x.row(i).sum();
        if m == 0 {
            (3.0 * s).sin() + 0.1 * rng.random::<f64>()
        } else {
            (s - 1.5).abs() + 0.2 * rng.random::<f64>()
        }
    });
    let q = uniform(&mut rng, 20, 3);
    let families = censored.then(|| {
        vec![Likelihood::censored(0.0, 1.0).unwrap(), Likelihood::censored(0.0, f64::INFINITY).unwrap()]
    });
    let y = if censored { y.mapv(|v| v.clamp(0.0, 1.0)) } else { y };
    let dir = tempfile::tempdir().unwrap();
    let layout = EnnLayout::new(dir.path(), false).unwrap();
    let model = EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, families).unwrap();
    Built { model, q, _dir: dir }
}

fn gaussian_params() -> ENNParams {
    ENNParams::new(7, 0.7, 0.05).unwrap().with_tau(0.3).unwrap()
}

/// Row-major (query, metric) shift of the mean from a zero-centred prior to the column-mean prior.
fn prior_shift(model: &EpistemicNearestNeighbors, params: &ENNParams, se_epi: &[f64]) -> Vec<f64> {
    let prior = crate::posterior::Prior::of_model(model, params);
    let m = model.num_metrics();
    se_epi
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let z = s / prior.y_scale()[i % m];
            prior.precision() * prior.y_mean(i % m) * z * z
        })
        .collect()
}

/// `base` laid out as (query, metric, repeat) plus the (query, metric) shift.
fn shifted(base: &[f64], shift: &[f64]) -> Vec<f64> {
    let reps = base.len() / shift.len();
    base.iter()
        .enumerate()
        .map(|(i, v)| v + shift[i / reps])
        .collect()
}

fn check_closed_form_numerics(name: &str) {
    let fx = fixture(name);
    let b = gaussian_model(false);
    let params = gaussian_params();
    let post = b
        .model
        .posterior(&b.q.view(), &params, &PosteriorFlags::new())
        .unwrap();
    let shift = prior_shift(&b.model, &params, &fx["se_epi"]);
    assert_close(
        "mu",
        post.latent_mean().iter().copied(),
        &shifted(&fx["mu"], &shift),
        1e-12,
    );
    assert_close(
        "se",
        post.latent_se(Uncertainty::Total).iter().copied(),
        &fx["se"],
        1e-12,
    );
    assert_close(
        "se_epi",
        post.latent_se(Uncertainty::Epistemic).iter().copied(),
        &fx["se_epi"],
        1e-12,
    );
    assert_close(
        "se_ale",
        post.latent_se(Uncertainty::Aleatoric).iter().copied(),
        &fx["se_ale"],
        1e-12,
    );
    assert_close(
        "se_quiet",
        post.latent_se(Uncertainty::Epistemic).iter().copied(),
        &fx["se_quiet"],
        1e-12,
    );
    let (draws, _) = b
        .model
        .posterior_function_draw(&b.q.view(), &params, &[1, 2, 3], &PosteriorFlags::new())
        .unwrap();
    assert_close(
        "draws",
        draws.iter().copied(),
        &shifted(&fx["draws"], &shift),
        1e-12,
    );
    let paramss = vec![
        params.clone(),
        ENNParams::new(7, 0.1, 0.3).unwrap(),
        ENNParams::new(7, 3.0, 0.01).unwrap().with_tau(1.0).unwrap(),
    ];
    let mut r = StdRng::seed_from_u64(5);
    let ll = crate::fit::subsample_loglik_model(&b.model, &paramss, 40, &mut r, None).unwrap();
    // Fit scores have no closed-form link to the zero-centred build, so they are pinned to this build's values.
    // The fixture keeps the pre-change values: the column-mean prior scores better where tau > 0 (entries 0 and 2).
    assert_close(
        "subsample_loglik",
        ll.iter().copied(),
        &[-126.01522064054699, -71.24902544981036, -175.274580067464],
        1e-10,
    );
    let old = &fx["subsample_loglik"];
    assert!(ll[0] > old[0] && ll[2] > old[2], "{ll:?} vs {old:?}");
}

#[test]
fn gaussian_posterior_draws_and_fit_scores_match_the_pre_change_build() {
    check_closed_form_numerics("gaussian");
}

/// The Censored latent mode is now a local Tobit fit, which differs from the pre-change
/// weighted average only where a neighbour sits on a bound. Everywhere else it must still match.
#[test]
fn censored_posterior_matches_the_pre_change_build_where_no_neighbour_is_on_a_bound() {
    let fx = fixture("censored");
    let b = gaussian_model(true);
    let params = gaussian_params();
    let flags = PosteriorFlags::new();
    let post = b.model.posterior(&b.q.view(), &params, &flags).unwrap();
    let internals = crate::posterior::compute_posterior_internals(&b.model, &b.q.view(), &params, &flags).unwrap();
    let m = b.model.num_metrics();
    let mut keep = Vec::new();
    for idx in &internals.idx {
        let (_, y, _) = b.model.train_rows_at(idx).unwrap();
        for (j, fam) in b.model.families().iter().enumerate() {
            let (lo, hi) = fam.support();
            keep.push(!y.column(j).iter().any(|&v| crate::likelihood::is_on_bound(v, lo, hi)));
        }
    }
    let kept = keep.iter().filter(|&&k| k).count();
    assert!(kept > m && kept < keep.len(), "the fixture must have both kinds of entries: {kept}");
    let pick = |a: &ArrayD<f64>, key: &str| {
        let got = a.iter().zip(&keep).filter(|(_, &k)| k).map(|(v, _)| *v);
        let want: Vec<f64> = fx[key].iter().zip(&keep).filter(|(_, &k)| k).map(|(v, _)| *v).collect();
        assert_close(key, got, &want, 1e-12);
    };
    let shift = prior_shift(&b.model, &params, &fx["se_epi"]);
    let mu: Vec<f64> = post
        .latent_mean()
        .iter()
        .zip(&shift)
        .map(|(v, d)| v - d)
        .collect();
    pick(
        &ArrayD::from_shape_vec(post.latent_mean().shape(), mu).unwrap(),
        "mu",
    );
    pick(&post.latent_se(Uncertainty::Total), "se");
    pick(&post.latent_se(Uncertainty::Epistemic), "se_epi");
    pick(&post.latent_se(Uncertainty::Aleatoric), "se_ale");
}

#[test]
fn gaussian_ucb_and_pareto_selections_match_the_pre_change_build() {
    let fx = fixture("gaussian");
    let b = gaussian_model(false);
    let post = b.model.posterior(&b.q.view(), &gaussian_params(), &PosteriorFlags::new()).unwrap();
    let col0 = |a: ArrayD<f64>| -> Array1<f64> { a.index_axis(Axis(1), 0).to_owned().into_dimensionality().unwrap() };
    let (_, upper) = post.bounds_at_z(1.7, Uncertainty::Epistemic);
    let (_, latent) = post.latent_bounds_at_z(1.7, Uncertainty::Epistemic);
    let mu = col0(post.latent_mean().clone());
    let se = col0(post.latent_se(Uncertainty::Epistemic));
    let upper = col0(upper);
    assert_close("ucb score", upper.iter().copied(), &(&mu + &(&se * 1.7)).to_vec(), 1e-15);
    let ucb = crate::UCBAcquisition::new(1.7)
        .select(&upper.view(), Some(&col0(latent).view()), 6, &mut StdRng::seed_from_u64(9))
        .unwrap();
    assert_close("ucb", ucb.iter().map(|&i| i as f64), &fx["ucb"], 0.0);
    let center: Array2<f64> = post.mean().into_dimensionality().unwrap();
    let width = post.confidence_width(0.95, Uncertainty::Epistemic).unwrap();
    let (lo, hi) = post.confidence_bounds(0.95, Uncertainty::Epistemic).unwrap();
    assert!((&hi - &lo - &width).iter().all(|d| d.abs() < 1e-12));
    let width: Array2<f64> = width.into_dimensionality().unwrap();
    let pareto = crate::ParetoAcquisition::new()
        .select(&center.view(), &width.view(), 7, &mut StdRng::seed_from_u64(9))
        .unwrap();
    assert_close("pareto", pareto.iter().map(|&i| i as f64), &fx["pareto"], 0.0);
}

fn count_case(name: &str, family: Likelihood, seed: u64) {
    let fx = fixture(name);
    let mut rng = StdRng::seed_from_u64(seed);
    let n = 80;
    let x = uniform(&mut rng, n, 1);
    let draw = |p: f64, rng: &mut StdRng| -> f64 {
        match family {
            Likelihood::Binomial { num_trials } => {
                (0..num_trials).filter(|_| rng.random::<f64>() < p).count() as f64
            }
            _ => {
                let lam = 6.0 * p;
                let (mut k, mut prod, lim) = (0.0, rng.random::<f64>(), (-lam).exp());
                while prod > lim {
                    k += 1.0;
                    prod *= rng.random::<f64>();
                }
                k
            }
        }
    };
    let y = Array2::from_shape_fn((n, 1), |(i, _)| draw(0.1 + 0.8 * x[[i, 0]], &mut rng));
    let q = uniform(&mut rng, 25, 1);
    let yq: Array1<f64> = (0..25).map(|i| draw(0.1 + 0.8 * q[[i, 0]], &mut rng)).collect();
    assert_close("yq", yq.iter().copied(), &fx["yq"], 0.0);
    let dir = tempfile::tempdir().unwrap();
    let layout = EnnLayout::new(dir.path(), false).unwrap();
    let model = EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, Some(vec![family]))
        .unwrap();
    let f0 = crate::posterior::Prior::of_model(&model, &ENNParams::new(1, 1.0, 1.0).unwrap())
        .latent_mean(&model.families()[0], 0);
    assert_close("f0", [f0], &fx["f0"], 1e-12);
    let params = ENNParams::new(6, 3.0, 1.0).unwrap().with_tau(0.3).unwrap();
    let post = model.posterior(&q.view(), &params, &PosteriorFlags::new()).unwrap();
    assert_close("f", post.latent_mean().iter().copied(), &fx["f"], COUNT_WEIGHT_TOL);
    assert_close("s", post.latent_se(Uncertainty::Epistemic).iter().copied(), &fx["s"], COUNT_WEIGHT_TOL);
    assert!(post.latent_se(Uncertainty::Aleatoric).iter().all(|&v| v == 0.0));
    assert_close("mean", post.mean().iter().copied(), &fx["mean"], COUNT_WEIGHT_TOL);
    let (lo, hi) = post.confidence_bounds(0.9, Uncertainty::Epistemic).unwrap();
    assert_close("lo90", lo.iter().copied(), &fx["lo90"], COUNT_WEIGHT_TOL);
    assert_close("hi90", hi.iter().copied(), &fx["hi90"], COUNT_WEIGHT_TOL);
    let y2 = yq.insert_axis(Axis(1)).into_dyn();
    assert_close("log_pmf", post.log_prob(&y2.view()).unwrap().iter().copied(), &fx["log_pmf"], COUNT_QUADRATURE_TOL);
}

#[test]
fn bernoulli_count_family_matches_pre_change_local_laplace() {
    count_case("bernoulli", Likelihood::bernoulli(), 21);
}

#[test]
fn binomial_count_family_matches_pre_change_local_laplace() {
    count_case("binomial10", Likelihood::Binomial { num_trials: 10 }, 22);
}

#[test]
fn poisson_count_family_matches_pre_change_local_laplace() {
    count_case("poisson", Likelihood::Poisson, 23);
}
