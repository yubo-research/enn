use super::*;
use crate::likelihood::{Likelihood, Uncertainty};
use crate::model::EpistemicNearestNeighbors;
use ndarray::{array, Array2};

fn unit_model_with_points_on_the_bounds() -> crate::test_helpers::TestModel {
    let train_x = array![[0.0], [1.0], [0.5], [0.25]];
    let train_y = array![[0.0], [1.0], [0.5], [0.0]];
    let fams = vec![Likelihood::censored(0.0, 1.0).unwrap()];
    crate::test_helpers::test_model_with(false, |layout| {
        EpistemicNearestNeighbors::new_with_storage(train_x, train_y, None, layout, Some(fams))
            .unwrap()
    })
}

#[test]
fn observations_on_a_bound_are_accepted_and_stored_as_given() {
    let model = unit_model_with_points_on_the_bounds();
    let (_, y, _) = model.train_rows_at(&[0, 1, 3]).unwrap();
    assert_eq!(y, array![[0.0], [1.0], [0.0]]);
    let scale = model.y_scale()[0];
    let want = (array![0.0_f64, 1.0, 0.5, 0.0].std(0.0)).max(1e-12);
    assert!(
        (scale - want).abs() < 1e-12,
        "y_scale must be the natural std: {scale} vs {want}"
    );
}

#[test]
fn observations_outside_the_bounds_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let built = EpistemicNearestNeighbors::new_with_storage(
        array![[0.0], [1.0]],
        array![[-0.1], [0.5]],
        None,
        crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
        Some(vec![Likelihood::censored(0.0, f64::INFINITY).unwrap()]),
    );
    let err = match built {
        Ok(_) => panic!("y below the lower bound must be rejected"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("outside the support"), "{err}");
}

#[test]
fn posterior_is_the_latent_gaussian_and_its_intervals_are_clipped() {
    let model = unit_model_with_points_on_the_bounds();
    let params = ENNParams::new(2, 1.0, 0.0).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.1], [0.9]];

    let latent = model
        .posterior_latent(&query.view(), &params, &flags)
        .unwrap();
    let public = model.posterior(&query.view(), &params, &flags).unwrap();
    assert_eq!(public, latent);
    assert_eq!(public.families(), model.families());

    let (lo, hi) = public.confidence_bounds(0.95, Uncertainty::Total).unwrap();
    for (l, h) in lo.iter().zip(hi.iter()) {
        assert!(
            (0.0..=1.0).contains(l) && (0.0..=1.0).contains(h),
            "{l} {h}"
        );
    }
    assert_eq!(
        lo[[0, 0]],
        0.0,
        "mass on the lower bound near x=0.1: {}",
        lo[[0, 0]]
    );
    let draws = public.sample(64, 3, Uncertainty::Total, None).unwrap();
    assert!(draws.iter().all(|&v| (0.0..=1.0).contains(&v)));
}

#[test]
fn published_function_draws_are_clipped_latent_draws() {
    let model = unit_model_with_points_on_the_bounds();
    let params = ENNParams::new(2, 1.0, 0.0).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.5], [0.05]];
    let seeds = vec![7i64, 8, 9];

    let (latent, _) = model
        .posterior_function_draw_latent(&query.view(), &params, &seeds, &flags)
        .unwrap();
    let (published, _) = model
        .posterior_function_draw(&query.view(), &params, &seeds, &flags)
        .unwrap();
    let (samples, batch, metrics) = latent.dim();
    assert_eq!(published.shape(), &[batch, metrics, samples]);
    assert!(published.iter().all(|&v| (0.0..=1.0).contains(&v)));
    for s in 0..samples {
        for b in 0..batch {
            let want = latent[[s, b, 0]].clamp(0.0, 1.0);
            assert_eq!(published[[b, 0, s]], want);
        }
    }
    assert!(
        latent.iter().any(|&v| !(0.0..=1.0).contains(&v)),
        "this query must produce at least one latent draw beyond the bounds"
    );
}

#[test]
fn conditional_posterior_accepts_whatif_on_the_bound_and_rejects_outside() {
    let model = unit_model_with_points_on_the_bounds();
    let params = ENNParams::new(2, 1.0, 0.0).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.4]];
    let x_whatif = array![[0.45]];

    let on_bound = model
        .conditional_posterior(
            &x_whatif.view(),
            &array![[0.0]].view(),
            None,
            &query.view(),
            &params,
            &flags,
        )
        .unwrap();
    assert!(on_bound.latent_mean()[[0, 0]].is_finite());
    let err = model
        .conditional_posterior(
            &x_whatif.view(),
            &array![[1.5]].view(),
            None,
            &query.view(),
            &params,
            &flags,
        )
        .expect_err("what-if y above the upper bound must be rejected");
    assert!(err.to_string().contains("outside the support"));
}

#[test]
fn upper_only_bound_clips_draws_and_intervals_from_above() {
    let train_x = array![[0.0], [1.0], [0.5]];
    let train_y = array![[1.0], [5.0], [2.5]];
    let bounds = vec![Likelihood::censored(f64::NEG_INFINITY, 5.0).unwrap()];
    let dir = tempfile::tempdir().unwrap();
    let model = EpistemicNearestNeighbors::new_with_storage(
        train_x,
        train_y,
        None,
        crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
        Some(bounds),
    )
    .unwrap();
    let params = ENNParams::new(2, 1.0, 0.0).unwrap();
    let flags = PosteriorFlags::new();
    let query = array![[0.95]];
    let (draws, _) = model
        .posterior_function_draw(&query.view(), &params, &[1i64, 2, 3, 4], &flags)
        .unwrap();
    assert!(draws.iter().all(|&v| v <= 5.0 && v.is_finite()));
    let post = model.posterior(&query.view(), &params, &flags).unwrap();
    let (lo, hi) = post.confidence_bounds(0.9, Uncertainty::Total).unwrap();
    assert!(lo[[0, 0]] < hi[[0, 0]] && hi[[0, 0]] <= 5.0);
}

fn poisson_model(n: usize) -> crate::test_helpers::TestModel {
    let x = Array2::from_shape_fn((n, 1), |(i, _)| i as f64 / n as f64);
    let y = x.mapv(|v| (6.0 * v).floor());
    crate::test_helpers::test_model_with(false, |layout| {
        EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, Some(vec![Likelihood::Poisson]))
            .unwrap()
    })
}

#[test]
fn count_posterior_is_the_same_on_every_entry_point() {
    let model = poisson_model(40);
    let params = ENNParams::new(5, 30.0, 1.0).unwrap().with_tau(0.1).unwrap();
    let flags = PosteriorFlags::new();
    let q = array![[0.1], [0.55], [0.93]];
    let post = model.posterior(&q.view(), &params, &flags).unwrap();
    let batch = model
        .batch_posterior(&q.view(), &[params.clone(), params.clone()], &flags)
        .unwrap();
    assert_eq!(batch.batch_entry(1).latent_mean(), post.latent_mean());
    let empty = Array2::<f64>::zeros((0, 1));
    let cond = model
        .conditional_posterior(&empty.view(), &empty.view(), None, &q.view(), &params, &flags)
        .unwrap();
    assert_eq!(cond.latent_mean(), post.latent_mean());
    let mean = post.mean();
    assert!(mean[[0, 0]] < mean[[1, 0]] && mean[[1, 0]] < mean[[2, 0]], "{mean:?}");
    assert!((mean[[2, 0]] - 5.0).abs() < 1.0, "{mean:?}");
}

#[test]
fn count_what_if_rows_pull_the_posterior_and_must_be_counts() {
    let model = poisson_model(40);
    let params = ENNParams::new(5, 30.0, 1.0).unwrap().with_tau(0.1).unwrap();
    let flags = PosteriorFlags::new();
    let q = array![[0.2]];
    let base = model.posterior(&q.view(), &params, &flags).unwrap().mean()[[0, 0]];
    let xw = array![[0.2], [0.2], [0.2]];
    let yw = array![[20.0], [20.0], [20.0]];
    let pulled = model
        .conditional_posterior(&xw.view(), &yw.view(), None, &q.view(), &params, &flags)
        .unwrap()
        .mean()[[0, 0]];
    assert!(pulled > base + 3.0, "{base} -> {pulled}");
    let bad = array![[2.5], [1.0], [1.0]];
    assert!(model
        .conditional_posterior(&xw.view(), &bad.view(), None, &q.view(), &params, &flags)
        .is_err());
}

#[test]
fn count_function_draws_are_coherent_with_latent_marginals_and_natural_after_publishing() {
    let model = poisson_model(60);
    let params = ENNParams::new(5, 30.0, 1.0).unwrap().with_tau(0.1).unwrap();
    let flags = PosteriorFlags::new();
    let q = array![[0.5], [0.5000001], [0.8]];
    let seeds: Vec<i64> = (0..4000).collect();
    let (latent, _) = model
        .posterior_function_draw_latent(&q.view(), &params, &seeds, &flags)
        .unwrap();
    let post = model.posterior(&q.view(), &params, &flags).unwrap();
    let s = post.latent_se(Uncertainty::Epistemic);
    for i in 0..3 {
        let col = latent.slice(ndarray::s![.., i, 0]);
        let (m, sd) = (col.mean().unwrap(), col.std(0.0));
        assert!((m - post.latent_mean()[[i, 0]]).abs() < 0.1 * s[[i, 0]] + 1e-9, "mean {i}");
        assert!((sd / s[[i, 0]] - 1.0).abs() < 0.1, "sd {i}: {sd} vs {}", s[[i, 0]]);
    }
    let nearby: f64 = (0..seeds.len()).map(|k| (latent[[k, 0, 0]] - latent[[k, 1, 0]]).abs()).sum();
    assert!(nearby / (seeds.len() as f64) < 1e-3, "draws at nearly equal x must agree");
    let (published, _) = model
        .posterior_function_draw(&q.view(), &params, &seeds[..5], &flags)
        .unwrap();
    for k in 0..5 {
        assert!((published[[2, 0, k]] - latent[[k, 2, 0]].exp()).abs() < 1e-9);
    }
}

#[test]
fn gaussian_light_path_matches_the_weighted_path_including_aleatoric() {
    let model = crate::test_helpers::test_model_with(false, |layout| {
        let (x, y) = (array![[0.0], [1.0], [0.5], [0.25]], array![[0.0], [1.0], [0.5], [0.0]]);
        EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, None).unwrap()
    });
    let params = ENNParams::new(3, 1.0, 0.2).unwrap().with_tau(0.4).unwrap();
    let flags = PosteriorFlags::new();
    let q = array![[0.1], [0.7]];
    let light = model.posterior(&q.view(), &params, &flags).unwrap();
    let full = compute_posterior_internals(&model, &q.view(), &params, &flags).unwrap();
    for (a, b) in [
        (light.latent_mean().clone(), full.mu.into_dyn()),
        (light.latent_se(Uncertainty::Epistemic), full.se_epi.into_dyn()),
        (light.latent_se(Uncertainty::Aleatoric), full.se_ale.into_dyn()),
    ] {
        assert!((a - b).iter().all(|d| d.abs() < 1e-12));
    }
}

#[test]
fn empty_count_model_returns_the_prior() {
    let dir = tempfile::tempdir().unwrap();
    let model = EpistemicNearestNeighbors::new_empty_with_families(
        1,
        1,
        crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
        None,
        Some(vec![Likelihood::bernoulli()]),
    )
    .unwrap();
    let params = ENNParams::new(3, 1.0, 1.0).unwrap();
    let post = model.posterior(&array![[0.3]].view(), &params, &PosteriorFlags::new()).unwrap();
    assert_eq!(post.latent_mean()[[0, 0]], 0.0);
    let s = post.latent_se(Uncertainty::Epistemic)[[0, 0]];
    assert!((s - 1.0 / crate::params::MIN_PRIOR_PRECISION.sqrt()).abs() < 1e-12);
    assert!((post.mean()[[0, 0]] - 0.5).abs() < 1e-12);
}

#[test]
fn count_ucb_on_the_natural_scale_ranks_like_latent_ucb() {
    let model = poisson_model(60);
    let params = ENNParams::new(5, 30.0, 1.0).unwrap().with_tau(0.1).unwrap();
    let q = Array2::from_shape_fn((40, 1), |(i, _)| (i as f64 + 0.5) / 40.0);
    let post = model.posterior(&q.view(), &params, &PosteriorFlags::new()).unwrap();
    let col = |a: ndarray::ArrayD<f64>| a.index_axis(ndarray::Axis(1), 0).to_owned();
    let (_, natural) = post.bounds_at_z(1.5, Uncertainty::Epistemic);
    let (_, latent) = post.latent_bounds_at_z(1.5, Uncertainty::Epistemic);
    let (natural, latent) = (col(natural), col(latent));
    let natural = natural.into_dimensionality::<ndarray::Ix1>().unwrap();
    let latent = latent.into_dimensionality::<ndarray::Ix1>().unwrap();
    for seed in 0..5 {
        use rand::SeedableRng;
        let ucb = crate::UCBAcquisition::new(1.5);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(seed);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(seed);
        let by_natural = ucb.select(&natural.view(), Some(&latent.view()), 7, &mut r1).unwrap();
        let by_latent = ucb.select(&latent.view(), None, 7, &mut r2).unwrap();
        assert_eq!(by_natural, by_latent);
    }
}

fn saturated_censored_model() -> crate::test_helpers::TestModel {
    let x = Array2::from_shape_fn((20, 1), |(i, _)| i as f64 / 20.0);
    let y = Array2::from_elem((20, 1), 1.0);
    crate::test_helpers::test_model_with(false, |layout| {
        let fams = Some(vec![Likelihood::censored(0.0, 1.0).unwrap()]);
        EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, fams).unwrap()
    })
}

#[test]
fn censored_mass_on_a_bound_follows_the_neighbours_instead_of_capping_at_one_half() {
    let model = saturated_censored_model();
    let params = ENNParams::new(5, 1.0, 0.1).unwrap().with_tau(0.3).unwrap();
    let q = array![[0.5]];
    let post = model.posterior(&q.view(), &params, &PosteriorFlags::new()).unwrap();
    assert!(post.latent_mean()[[0, 0]] > 1.0, "{:?}", post.latent_mean());
    let p_hi = post.log_prob(&array![[1.0]].into_dyn().view()).unwrap()[[0, 0]].exp();
    // Old code: exactly 0.5. Laplace's rule of succession for 5 of 5 neighbours gives 6/7.
    assert!(p_hi > 0.8, "every neighbour is at the bound, so P(y = hi) = {p_hi}");
    assert_eq!(post.mean()[[0, 0]], 1.0);
}

#[test]
fn censored_function_draws_are_coherent_with_the_tobit_marginals() {
    let model = unit_model_with_points_on_the_bounds();
    let params = ENNParams::new(3, 1.0, 0.2).unwrap().with_tau(0.4).unwrap();
    let flags = PosteriorFlags::new();
    let q = array![[0.05], [0.9]];
    let seeds: Vec<i64> = (0..4000).collect();
    let (latent, _) = model
        .posterior_function_draw_latent(&q.view(), &params, &seeds, &flags)
        .unwrap();
    let post = model.posterior(&q.view(), &params, &flags).unwrap();
    let s = post.latent_se(Uncertainty::Epistemic);
    for i in 0..2 {
        let col = latent.slice(ndarray::s![.., i, 0]);
        let (m, sd) = (col.mean().unwrap(), col.std(0.0));
        assert!((m - post.latent_mean()[[i, 0]]).abs() < 0.1 * s[[i, 0]], "mean {i}");
        assert!((sd / s[[i, 0]] - 1.0).abs() < 0.1, "sd {i}: {sd} vs {}", s[[i, 0]]);
    }
}
