use super::*;
use crate::model::EpistemicNearestNeighbors;
use ndarray::array;

fn unit_model_with_points_on_the_bounds() -> crate::test_helpers::TestModel {
    let train_x = array![[0.0], [1.0], [0.5], [0.25]];
    let train_y = array![[0.0], [1.0], [0.5], [0.0]];
    let bounds = array![[0.0, 1.0]];
    crate::test_helpers::test_model_with(false, |layout| {
        EpistemicNearestNeighbors::new_with_storage(train_x, train_y, None, layout, Some(bounds))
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
        Some(array![[0.0, f64::INFINITY]]),
    );
    let err = match built {
        Ok(_) => panic!("y below the lower bound must be rejected"),
        Err(e) => e,
    };
    assert!(err.to_string().contains("outside y_bounds"), "{err}");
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
    assert_eq!(public.mu, latent.mu);
    assert_eq!(public.se, latent.se);
    assert!(
        public.y_bounds.is_some(),
        "the posterior must carry the bounds"
    );

    let (lo, hi) = public.confidence_interval(0.95).unwrap();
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
    let draws = public.sample(64, 3, None).unwrap();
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
            &query.view(),
            &params,
            &flags,
        )
        .unwrap();
    assert!(on_bound.mu[[0, 0]].is_finite());
    let err = model
        .conditional_posterior(
            &x_whatif.view(),
            &array![[1.5]].view(),
            &query.view(),
            &params,
            &flags,
        )
        .expect_err("what-if y above the upper bound must be rejected");
    assert!(err.to_string().contains("outside y_bounds"));
}

#[test]
fn upper_only_bound_clips_draws_and_intervals_from_above() {
    let train_x = array![[0.0], [1.0], [0.5]];
    let train_y = array![[1.0], [5.0], [2.5]];
    let bounds = array![[f64::NEG_INFINITY, 5.0]];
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
    let (lo, hi) = post.confidence_interval(0.9).unwrap();
    assert!(lo[[0, 0]] < hi[[0, 0]] && hi[[0, 0]] <= 5.0);
}
