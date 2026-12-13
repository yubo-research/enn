use ndarray::{ArrayD, IxDyn};

use super::tests_bounds::grid;
use super::*;
use crate::likelihood::censored_normal_logpdf;

const KINDS: [Uncertainty; 3] = [Uncertainty::Epistemic, Uncertainty::Aleatoric, Uncertainty::Total];

#[test]
fn every_interval_covers_at_least_its_level_and_gaussian_covers_exactly() {
    let d = grid();
    let n = 20_000;
    let mc = 3.0 * (0.25 / n as f64).sqrt();
    for kind in KINDS {
        let draws = d.sample(n, 17, kind, None).unwrap();
        for level in [0.5, 0.9] {
            let (lo, hi) = d.confidence_bounds(level, kind).unwrap();
            for (flat, (l, h)) in lo.iter().zip(hi.iter()).enumerate() {
                let start = flat * n;
                let row = &draws.as_slice().unwrap()[start..start + n];
                let inside = row.iter().filter(|&&v| *l <= v && v <= *h).count() as f64 / n as f64;
                let fam = d.family_of(flat);
                let degenerate = *l == *h;
                assert!(inside >= level - mc || degenerate, "{fam:?} {kind:?} {level}: {inside}");
                let exact = *fam == Likelihood::Gaussian && *h > *l;
                if exact {
                    assert!((inside - level).abs() < mc, "{kind:?} {level}: {inside}");
                }
            }
        }
    }
}

#[test]
fn samples_stay_in_the_support_and_are_reproducible() {
    let d = grid();
    for kind in KINDS {
        let a = d.sample(200, 3, kind, None).unwrap();
        assert_eq!(a.shape(), &[5, 6, 200]);
        assert_eq!(a, d.sample(200, 3, kind, None).unwrap());
        for (flat, chunk) in a.as_slice().unwrap().chunks(200).enumerate() {
            let fam = d.family_of(flat);
            assert!(chunk.iter().all(|&v| fam.check_y(v).is_ok() || kind == Uncertainty::Epistemic && fam.clip(v) == v));
        }
    }
    let clipped = d.sample(500, 4, Uncertainty::Total, Some(0.5)).unwrap();
    let sd = d.latent_se(Uncertainty::Total)[[0, 0]];
    let f = d.latent_mean()[[0, 0]];
    let gaussian = clipped.index_axis(ndarray::Axis(0), 0);
    let gaussian = gaussian.index_axis(ndarray::Axis(0), 0);
    assert!(gaussian.iter().all(|v| (v - f).abs() <= 0.5 * sd + 1e-12), "clip bounds ε");
}

#[test]
fn count_aleatoric_samples_average_to_the_plug_in_mean() {
    let d = ENNDistribution::new(
        vec![Likelihood::Poisson, Likelihood::Binomial { num_trials: 8 }],
        ArrayD::from_shape_vec(IxDyn(&[1, 2]), vec![1.2, -0.4]).unwrap(),
        ArrayD::from_elem(IxDyn(&[1, 2]), 0.3),
        ArrayD::zeros(IxDyn(&[1, 2])),
        None,
    )
    .unwrap();
    let draws = d.sample(40_000, 9, Uncertainty::Aleatoric, None).unwrap();
    let mean = d.mean();
    for j in 0..2 {
        let avg = draws.index_axis(ndarray::Axis(1), j).mean().unwrap();
        assert!((avg - mean[[0, j]]).abs() < 0.05 * mean[[0, j]].max(1.0), "{j}: {avg}");
    }
}

#[test]
fn log_prob_is_normalized_and_matches_the_closed_forms() {
    let d = grid();
    let f = d.latent_mean().clone();
    let sd = d.latent_se(Uncertainty::Total);
    let mut y = d.mean();
    for (i, v) in y.iter_mut().enumerate() {
        if !d.family_of(i).is_closed_form() {
            *v = v.round();
        }
    }
    let lp = d.log_prob(&y.view()).unwrap();
    for i in 0..5 {
        let want = censored_normal_logpdf(y[[i, 1]], f[[i, 1]], sd[[i, 1]], 0.0, 1.0);
        assert!((lp[[i, 1]] - want).abs() < 1e-12);
        let r = (y[[i, 0]] - f[[i, 0]]) / sd[[i, 0]];
        let gauss = -0.5 * (2.0 * std::f64::consts::PI).ln() - sd[[i, 0]].ln() - 0.5 * r * r;
        assert!((lp[[i, 0]] - gauss).abs() < 1e-12);
    }
    let one = |fam: Likelihood, top: usize| {
        let row = ENNDistribution::new(
            vec![fam],
            ArrayD::from_elem(IxDyn(&[1, 1]), 0.6),
            ArrayD::from_elem(IxDyn(&[1, 1]), 0.7),
            ArrayD::zeros(IxDyn(&[1, 1])),
            None,
        )
        .unwrap();
        (0..=top)
            .map(|y| row.log_prob(&ArrayD::from_elem(IxDyn(&[1, 1]), y as f64).view()).unwrap()[[0, 0]].exp())
            .sum::<f64>()
    };
    assert!((one(Likelihood::Binomial { num_trials: 10 }, 10) - 1.0).abs() < 1e-6);
    assert!((one(Likelihood::Poisson, 200) - 1.0).abs() < 1e-6);
    assert!(d.log_prob(&ArrayD::<f64>::zeros(IxDyn(&[1, 6])).view()).is_err());
    let off_support = ArrayD::from_elem(IxDyn(&[5, 6]), 0.5);
    assert!(d.log_prob(&off_support.view()).is_err(), "0.5 is not a count");
}
