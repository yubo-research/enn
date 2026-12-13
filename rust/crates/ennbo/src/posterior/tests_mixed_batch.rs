use super::*;
use crate::likelihood::Uncertainty;
use ndarray::{array, s};

fn small_model(yvar: Option<Array2<f64>>) -> crate::test_helpers::TestModel {
    let x = array![[0.0], [1.0], [2.0]];
    let y = array![[1.0], [5.0], [30.0]];
    crate::test_helpers::test_model(x, y, yvar, false)
}

fn excl() -> PosteriorFlags {
    PosteriorFlags::new().with_exclude_nearest(true)
}

fn assert_rows_match_alone(batch: &DrawInternals, alone: &[DrawInternals]) {
    for (r, one) in alone.iter().enumerate() {
        assert_eq!(batch.mu.slice(s![r, ..]), one.mu.slice(s![0, ..]), "row {r} mu");
        assert_eq!(batch.se.slice(s![r, ..]), one.se.slice(s![0, ..]), "row {r} se");
        assert_eq!(batch.idx[r], one.idx[0], "row {r} idx");
    }
}

#[test]
fn exclude_nearest_rows_do_not_depend_on_the_batch() {
    for yvar in [None, Some(Array2::from_elem((3, 1), 0.3))] {
        let model = small_model(yvar);
        let params = ENNParams::new(10, 1.0, 0.1).unwrap();
        let query = array![[0.5], [0.0], [2.0]];
        let batch = compute_posterior_internals(&model, &query.view(), &params, &excl()).unwrap();
        let alone: Vec<DrawInternals> = (0..query.nrows())
            .map(|r| {
                let q = query.slice(s![r..r + 1, ..]);
                compute_posterior_internals(&model, &q, &params, &excl()).unwrap()
            })
            .collect();
        assert_rows_match_alone(&batch, &alone);
        assert_eq!(batch.idx[0].len(), 3);
        assert_eq!(batch.idx[1].len(), 2);
    }
}

#[test]
fn conditional_exclude_nearest_rows_do_not_depend_on_the_batch() {
    let model = small_model(None);
    let params = ENNParams::new(10, 1.0, 0.1).unwrap();
    let (xw, yw) = (array![[3.0]], array![[-4.0]]);
    let cond = |q: &ArrayView2<f64>| {
        compute_conditional_posterior_internals(&model, q, &xw.view(), &yw.view(), None, &params, &excl())
            .unwrap()
    };
    for query in [array![[0.0], [0.5]], array![[0.5], [0.0]], array![[3.0], [0.5], [0.0]]] {
        let batch = cond(&query.view());
        let alone: Vec<DrawInternals> =
            (0..query.nrows()).map(|r| cond(&query.slice(s![r..r + 1, ..]))).collect();
        assert_rows_match_alone(&batch, &alone);
    }
}

#[test]
fn padded_neighbors_do_not_change_draws() {
    let model = small_model(None);
    let params = ENNParams::new(10, 1.0, 0.1).unwrap();
    let query = array![[0.0], [0.5]];
    let batch = compute_posterior_internals(&model, &query.view(), &params, &excl()).unwrap();
    let one = compute_posterior_internals(&model, &query.slice(s![0..1, ..]), &params, &excl())
        .unwrap();
    let seeds = [3i64, 11];
    let d_batch = super::draw_compute::draw_from_internals(&model, &batch, &seeds).unwrap();
    let d_one = super::draw_compute::draw_from_internals(&model, &one, &seeds).unwrap();
    assert_eq!(d_batch.slice(s![.., 0, ..]), d_one.slice(s![.., 0, ..]));
}

#[test]
fn neighbors_pad_short_rows_with_minus_one() {
    let model = small_model(None);
    let got = model.neighbors(&array![[0.0], [0.5]].view(), 10, true).unwrap();
    assert_eq!(got, array![[1, 2, -1], [0, 1, 2]]);
    let dist = model.posterior(&array![[0.0], [0.5]].view(), &ENNParams::new(10, 1.0, 0.1).unwrap(), &excl()).unwrap();
    assert_eq!(dist.idx().unwrap(), &array![[1, 2, -1], [0, 1, 2]]);
    assert!(dist.latent_se(Uncertainty::Total).iter().all(|v| v.is_finite()));
}

fn noisy_model(noise: f64) -> crate::test_helpers::TestModel {
    let x = array![[0.0], [0.5], [1.5], [2.0]];
    let y = array![[5.0], [5.0], [5.0], [5.0]];
    crate::test_helpers::test_model(x, y, Some(Array2::from_elem((4, 1), noise)), false)
}

#[test]
fn whatif_rows_carry_their_yvar_like_added_rows() {
    let noise = 100.0;
    let params = ENNParams::new(5, 1.0, 0.1).unwrap();
    let flags = PosteriorFlags::new();
    let q = array![[1.0]];
    let (xw, yw, vw) = (array![[1.0]], array![[0.0]], array![[noise]]);
    let model = noisy_model(noise);
    let cond = compute_conditional_posterior_internals(
        &model, &q.view(), &xw.view(), &yw.view(), Some(&vw.view()), &params, &flags,
    )
    .unwrap();
    let x_all = array![[0.0], [0.5], [1.5], [2.0], [1.0]];
    let y_all = array![[5.0], [5.0], [5.0], [5.0], [0.0]];
    let added = crate::test_helpers::test_model(
        x_all, y_all, Some(Array2::from_elem((5, 1), noise)), false,
    );
    let prior_model = compute_posterior_internals(&added, &q.view(), &params, &flags).unwrap();
    assert!((cond.mu[[0, 0]] - prior_model.mu[[0, 0]]).abs() < 1e-9 * prior_model.mu[[0, 0]].abs().max(1.0));
    assert!((cond.se[[0, 0]] - prior_model.se[[0, 0]]).abs() < 1e-9 * prior_model.se[[0, 0]]);
    let noiseless = compute_conditional_posterior_internals(
        &model, &q.view(), &xw.view(), &yw.view(), Some(&array![[0.0]].view()), &params, &flags,
    )
    .unwrap();
    assert!(noiseless.mu[[0, 0]] < cond.mu[[0, 0]]);
}

#[test]
fn yvar_whatif_is_required_exactly_when_the_model_has_yvar() {
    let params = ENNParams::new(3, 1.0, 0.1).unwrap();
    let flags = PosteriorFlags::new();
    let (q, xw, yw, vw) = (array![[1.0]], array![[1.0]], array![[0.0]], array![[1.0]]);
    let run = |m: &EpistemicNearestNeighbors, v: Option<&ArrayView2<f64>>| {
        compute_conditional_posterior_internals(m, &q.view(), &xw.view(), &yw.view(), v, &params, &flags)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    let noisy = noisy_model(1.0);
    assert!(run(&noisy, None).unwrap_err().contains("yvar_whatif is required"));
    assert!(run(&noisy, Some(&vw.view())).is_ok());
    assert!(run(&noisy, Some(&array![[-1.0]].view())).unwrap_err().contains(">= 0"));
    assert!(run(&noisy, Some(&array![[1.0, 1.0]].view())).is_err());
    let plain = small_model(None);
    assert!(run(&plain, Some(&vw.view())).unwrap_err().contains("must not be given"));
    assert!(run(&plain, None).is_ok());
}

fn lattice(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut s = seed;
    Array2::from_shape_fn((n, d), |_| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    })
}

/// Issue #50: `runs` blocks of adjacent rows, each sharing its first `p` features.
fn shared_prefix_queries(
    train: &Array2<f64>,
    runs: usize,
    per_run: usize,
    p: usize,
) -> Array2<f64> {
    let d = train.ncols();
    let tails = lattice(runs * per_run, d, 99);
    let mut q = Array2::from_shape_fn((runs * per_run, d), |(i, j)| {
        if j < p {
            train[[i / per_run, j]]
        } else {
            tails[[i, j]]
        }
    });
    q.row_mut(0).assign(&train.row(0));
    q
}

fn assert_batch_equals_rows_alone(
    model: &EpistemicNearestNeighbors,
    query: &Array2<f64>,
    flags: &PosteriorFlags,
) {
    let params = ENNParams::new(7, 1.0, 0.1).unwrap();
    let batch = compute_posterior_internals(model, &query.view(), &params, flags).unwrap();
    for r in 0..query.nrows() {
        let one =
            compute_posterior_internals(model, &query.slice(s![r..r + 1, ..]), &params, flags)
                .unwrap();
        assert_eq!(batch.idx[r], one.idx[0], "row {r} idx");
        assert_eq!(
            batch.l2.slice(s![r, ..]),
            one.l2.slice(s![0, ..]),
            "row {r} l2"
        );
        assert_eq!(
            batch.w_normalized.slice(s![r, .., ..]),
            one.w_normalized.slice(s![0, .., ..]),
            "row {r} w"
        );
        for (b, o) in [
            (&batch.mu, &one.mu),
            (&batch.se, &one.se),
            (&batch.se_epi, &one.se_epi),
            (&batch.se_ale, &one.se_ale),
        ] {
            assert_eq!(b.slice(s![r, ..]), o.slice(s![0, ..]), "row {r}");
        }
    }
}

#[test]
fn shared_prefix_batches_match_rows_queried_alone() {
    let (n, d) = (300, 10);
    let x = lattice(n, d, 7);
    let y = x.sum_axis(ndarray::Axis(1)).insert_axis(ndarray::Axis(1));
    let query = shared_prefix_queries(&x, 3, 30, 8);
    for yvar in [None, Some(Array2::from_elem((n, 1), 0.05))] {
        let model = crate::test_helpers::test_model(x.clone(), y.clone(), yvar, false);
        for flags in [PosteriorFlags::new(), excl()] {
            assert_batch_equals_rows_alone(&model, &query, &flags);
        }
    }
    let mut scaled = crate::test_helpers::test_model(x.clone(), y, None, true);
    let scale = ndarray::Array1::from_shape_fn(d, |j| 0.3 + 0.1 * j as f64);
    scaled.set_metric_scale(scale, false).unwrap();
    assert_batch_equals_rows_alone(&scaled, &query, &excl());
}
