//! Contract of the prior every posterior has: far from all observations, the latent mean of every family tends to
//! link(mean of the observed y), and a what-if posterior uses the mean of the training plus what-if rows.
use ndarray::{array, concatenate, Array2, Axis};

use crate::layout::EnnLayout;
use crate::likelihood::Likelihood;
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNParams, PosteriorFlags};

struct Case {
    family: Likelihood,
    y: Array2<f64>,
    y_whatif: Array2<f64>,
}

fn x_train() -> Array2<f64> {
    Array2::from_shape_fn((12, 2), |(i, j)| ((i * 5 + j * 3) % 7) as f64 / 7.0)
}

fn column(values: [f64; 12]) -> Array2<f64> {
    Array2::from_shape_vec((12, 1), values.to_vec()).unwrap()
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            family: Likelihood::Gaussian,
            y: column([5.0, 7.5, 6.0, 9.0, 4.0, 6.5, 8.0, 5.5, 7.0, 6.0, 30.0, 5.0]),
            y_whatif: array![[1.0], [2.0]],
        },
        Case {
            family: Likelihood::censored(0.0, 10.0).unwrap(),
            y: column([
                10.0, 10.0, 6.0, 9.0, 0.0, 6.5, 10.0, 5.5, 7.0, 6.0, 3.0, 5.0,
            ]),
            y_whatif: array![[0.0], [10.0]],
        },
        Case {
            family: Likelihood::bernoulli(),
            y: column([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
            y_whatif: array![[0.0], [0.0]],
        },
        Case {
            family: Likelihood::Binomial { num_trials: 5 },
            y: column([4.0, 5.0, 1.0, 3.0, 0.0, 2.0, 5.0, 4.0, 3.0, 2.0, 1.0, 4.0]),
            y_whatif: array![[5.0], [5.0]],
        },
        Case {
            family: Likelihood::Poisson,
            y: column([3.0, 0.0, 7.0, 2.0, 12.0, 4.0, 1.0, 5.0, 3.0, 2.0, 0.0, 9.0]),
            y_whatif: array![[20.0], [15.0]],
        },
    ]
}

fn build(
    x: Array2<f64>,
    y: Array2<f64>,
    family: Likelihood,
) -> (EpistemicNearestNeighbors, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let layout = EnnLayout::new(dir.path(), false).unwrap();
    let model = EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, Some(vec![family]))
        .unwrap();
    (model, dir)
}

/// Queries on a ray leaving the convex hull of the training x, at distances 1, 10, ..., 1e6 from it.
fn ray() -> Array2<f64> {
    Array2::from_shape_fn((7, 2), |(i, _)| 1.0 + 10f64.powi(i as i32))
}

fn gaps_to(target: f64, mu: &ndarray::ArrayD<f64>) -> Vec<f64> {
    mu.iter().map(|v| (v - target).abs()).collect()
}

/// Neighbour weights fall as 1/d^2, so Gaussian and count gaps fall 100x per decade of distance. A neighbour on a
/// Censored bound pulls with slope ~0.8 sqrt(w), so Censored gaps fall only ~10x per decade; 5x is the bound used.
fn assert_tends_to(name: &str, target: f64, mu: &ndarray::ArrayD<f64>) {
    let gaps = gaps_to(target, mu);
    let far = &gaps[gaps.len() - 3..];
    assert!(
        far.windows(2).all(|g| g[1] <= 0.2 * g[0] + 1e-12),
        "{name}: gaps {gaps:?} must keep shrinking"
    );
    assert!(
        far[2] < 1e-3 * target.abs().max(1.0),
        "{name}: far gap {} to {target}",
        far[2]
    );
    assert!(
        gaps[0] > 10.0 * far[2],
        "{name}: near the data the neighbours must still matter: {gaps:?}"
    );
}

fn mean(y: &Array2<f64>) -> f64 {
    y.mean().unwrap()
}

#[test]
fn far_from_the_data_every_family_tends_to_the_link_of_the_column_mean() {
    let flags = PosteriorFlags::new();
    for tau in [0.0, 1.0] {
        let params = ENNParams::new(4, 1.0, 0.1).unwrap().with_tau(tau).unwrap();
        for case in cases() {
            let (model, _dir) = build(x_train(), case.y.clone(), case.family);
            let post = model.posterior(&ray().view(), &params, &flags).unwrap();
            let target = case.family.link(mean(&case.y));
            assert_tends_to(
                &format!("{:?} tau={tau}", case.family),
                target,
                post.latent_mean(),
            );
        }
    }
}

#[test]
fn far_from_the_data_a_whatif_posterior_tends_to_the_mean_of_training_and_whatif_rows() {
    let flags = PosteriorFlags::new();
    let params = ENNParams::new(4, 1.0, 0.1).unwrap();
    let x_whatif = array![[0.2, 0.3], [0.6, 0.1]];
    for case in cases() {
        let (model, _dir) = build(x_train(), case.y.clone(), case.family);
        let post = model
            .conditional_posterior(
                &x_whatif.view(),
                &case.y_whatif.view(),
                None,
                &ray().view(),
                &params,
                &flags,
            )
            .unwrap();
        let both = concatenate![Axis(0), case.y, case.y_whatif];
        assert_tends_to(
            &format!("{:?}", case.family),
            case.family.link(mean(&both)),
            post.latent_mean(),
        );
    }
}

#[test]
fn a_whatif_posterior_equals_the_posterior_of_the_augmented_model_for_every_family() {
    let flags = PosteriorFlags::new();
    let params = ENNParams::new(4, 1.0, 0.1).unwrap().with_tau(0.3).unwrap();
    let x_whatif = array![[0.2, 0.3], [0.6, 0.1]];
    let q = array![[0.1, 0.1], [0.5, 0.5], [0.9, 0.2], [3.0, 3.0]];
    for case in cases() {
        let (model, _d1) = build(x_train(), case.y.clone(), case.family);
        let x_all = concatenate![Axis(0), x_train(), x_whatif];
        let (augmented, _d2) = build(
            x_all,
            concatenate![Axis(0), case.y, case.y_whatif],
            case.family,
        );
        let cond = model
            .conditional_posterior(
                &x_whatif.view(),
                &case.y_whatif.view(),
                None,
                &q.view(),
                &params,
                &flags,
            )
            .unwrap();
        let aug = augmented.posterior(&q.view(), &params, &flags).unwrap();
        let unc = crate::likelihood::Uncertainty::Total;
        let gap = (cond.latent_mean() - aug.latent_mean())
            .mapv(f64::abs)
            .fold(0.0_f64, |m, &v| m.max(v));
        let se_gap = (cond.latent_se(unc) - aug.latent_se(unc))
            .mapv(f64::abs)
            .fold(0.0_f64, |m, &v| m.max(v));
        assert!(
            gap < 1e-9 && se_gap < 1e-9,
            "{:?}: mean gap {gap}, se gap {se_gap}",
            case.family
        );
    }
}

#[test]
fn whatif_function_draws_equal_the_draws_of_the_augmented_model_for_every_family() {
    use crate::traits::PosteriorComputation;
    let flags = PosteriorFlags::new();
    let params = ENNParams::new(4, 1.0, 0.1).unwrap().with_tau(0.3).unwrap();
    let x_whatif = array![[0.2, 0.3], [0.6, 0.1]];
    let q = array![[0.1, 0.1], [0.5, 0.5], [0.9, 0.2], [3.0, 3.0]];
    let seeds = [1_i64, 7, 42];
    for case in cases() {
        let (model, _d1) = build(x_train(), case.y.clone(), case.family);
        let x_all = concatenate![Axis(0), x_train(), x_whatif];
        let (augmented, _d2) = build(
            x_all,
            concatenate![Axis(0), case.y, case.y_whatif],
            case.family,
        );
        let (cond, _) = model
            .conditional_posterior_function_draw(
                &x_whatif.view(),
                &case.y_whatif.view(),
                None,
                &q.view(),
                &params,
                &seeds,
                &flags,
            )
            .unwrap();
        let (aug, _) = PosteriorComputation::posterior_function_draw(
            &augmented,
            &q.view(),
            &params,
            &seeds,
            &flags,
        )
        .unwrap();
        assert_eq!(cond.shape(), aug.shape());
        let gap = (&cond - &aug)
            .mapv(f64::abs)
            .fold(0.0_f64, |m, &v| m.max(v));
        assert!(gap < 1e-9, "{:?}: draw gap {gap}", case.family);
    }
}
