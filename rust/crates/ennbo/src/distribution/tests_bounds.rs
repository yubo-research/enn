use ndarray::{ArrayD, IxDyn};

use super::bounds::z_crit;
use super::*;

pub(super) fn families() -> Vec<Likelihood> {
    vec![
        Likelihood::Gaussian,
        Likelihood::censored(0.0, 1.0).unwrap(),
        Likelihood::censored(0.0, f64::INFINITY).unwrap(),
        Likelihood::bernoulli(),
        Likelihood::Binomial { num_trials: 10 },
        Likelihood::Poisson,
    ]
}

/// One row per `(f, s_epi, s_ale)` case, one column per family in [`families`].
pub(super) fn grid() -> ENNDistribution {
    let fams = families();
    let m = fams.len();
    let fam_list = fams.clone();
    let cases = [(0.05, 0.1, 0.2), (0.5, 0.3, 0.05), (-1.0, 0.8, 0.0), (2.0, 0.05, 1.0), (0.97, 0.02, 0.1)];
    let n = cases.len();
    let mk = |pick: fn(&(f64, f64, f64)) -> f64| {
        ArrayD::from_shape_fn(IxDyn(&[n, m]), |ix| {
            let v = pick(&cases[ix[0]]);
            if fams[ix[1]].is_closed_form() { v } else { v * 1.3 }
        })
    };
    let s_ale = ArrayD::from_shape_fn(IxDyn(&[n, m]), |ix| {
        if fams[ix[1]].is_closed_form() { cases[ix[0]].2 } else { 0.0 }
    });
    let (f, s_epi) = (mk(|c| c.0), mk(|c| c.1));
    ENNDistribution::new(fam_list, f, s_epi, s_ale, None).unwrap()
}

const KINDS: [Uncertainty; 3] = [Uncertainty::Epistemic, Uncertainty::Aleatoric, Uncertainty::Total];

#[test]
fn se_accessors_are_half_widths_of_the_latent_bounds_at_every_level() {
    let d = grid();
    let closed: Vec<usize> = (0..3).collect();
    let fams: Vec<Likelihood> = closed.iter().map(|&j| d.families()[j]).collect();
    let pick = |a: &ArrayD<f64>| a.select(ndarray::Axis(1), &closed);
    let normal = ENNNormal::try_from(
        ENNDistribution::new(fams, pick(&d.f), pick(&d.s_epi), pick(&d.s_ale), None).unwrap(),
    )
    .unwrap();
    for level in [0.1, 0.3, 0.5, 0.9, 0.99] {
        let z = z_crit(level).unwrap();
        for (kind, se) in [
            (Uncertainty::Epistemic, normal.se_epi()),
            (Uncertainty::Aleatoric, normal.se_ale()),
            (Uncertainty::Total, normal.se()),
        ] {
            let (lo, hi) = normal.latent_confidence_bounds(level, kind).unwrap();
            for ((l, h), s) in lo.iter().zip(hi.iter()).zip(se.iter()) {
                assert!(((h - l) / (2.0 * z) - s).abs() < 1e-12 * s.max(1.0), "{kind:?} {level}");
            }
        }
    }
    assert_eq!(normal.mu(), normal.latent_mean());
    assert!(ENNNormal::try_from(grid()).is_err());
    let back: ENNDistribution = normal.clone().into();
    assert_eq!(back, normal.into_inner());
}

#[test]
fn intervals_nest_grow_with_level_and_contain_the_mean() {
    let d = grid();
    let mean = d.mean();
    for level in [0.3, 0.5, 0.9, 0.99] {
        let (elo, ehi) = d.confidence_bounds(level, Uncertainty::Epistemic).unwrap();
        let (alo, ahi) = d.confidence_bounds(level, Uncertainty::Aleatoric).unwrap();
        let (tlo, thi) = d.confidence_bounds(level, Uncertainty::Total).unwrap();
        for i in 0..d.len() {
            let fam = d.family_of(i);
            let (e, a, t) = ((elo[i_ix(&d, i)], ehi[i_ix(&d, i)]), (alo[i_ix(&d, i)], ahi[i_ix(&d, i)]), (tlo[i_ix(&d, i)], thi[i_ix(&d, i)]));
            assert!(t.0 <= e.0 + 1e-12 && e.1 <= t.1 + 1e-12, "{fam:?} epi ⊄ total at {level}: {e:?} {t:?}");
            assert!(t.0 <= a.0 + 1e-12 && a.1 <= t.1 + 1e-12, "{fam:?} ale ⊄ total at {level}: {a:?} {t:?}");
            let m = mean[i_ix(&d, i)];
            assert!(e.0 <= m && m <= e.1, "{fam:?}: mean {m} outside {e:?}");
            let (lo, hi) = fam.support();
            for v in [e.0, e.1, a.0, a.1, t.0, t.1] {
                assert!(lo <= v && v <= hi, "{fam:?}: {v} outside the support");
            }
        }
        for kind in KINDS {
            let (lo, hi) = d.confidence_bounds(level, kind).unwrap();
            let (wlo, whi) = d.confidence_bounds(0.5 * (1.0 + level), kind).unwrap();
            assert!(wlo.iter().zip(lo.iter()).all(|(w, l)| w <= l));
            assert!(whi.iter().zip(hi.iter()).all(|(w, h)| w >= h));
        }
    }
}

fn i_ix(d: &ENNDistribution, flat: usize) -> IxDyn {
    let m = d.families().len();
    IxDyn(&[flat / m, flat % m])
}

#[test]
fn closed_form_bounds_are_the_clipped_gaussian_interval() {
    let d = grid();
    let z = z_crit(0.95).unwrap();
    let (lo, hi) = d.confidence_bounds(0.95, Uncertainty::Total).unwrap();
    let (f, s) = (d.f[[0, 0]], (0.1f64.powi(2) + 0.2f64.powi(2)).sqrt());
    assert!((lo[[0, 0]] - (f - z * s)).abs() < 1e-12 && (hi[[0, 0]] - (f + z * s)).abs() < 1e-12);
    assert_eq!(lo[[0, 1]], 0.0, "spills below 0 and is clipped");
    let (elo, _) = d.confidence_bounds(0.95, Uncertainty::Epistemic).unwrap();
    assert_eq!(elo[[0, 1]], 0.0);
    assert!(d.confidence_bounds(1.0, Uncertainty::Total).is_err());
    let (up, _) = (d.bounds_at_z(1.7, Uncertainty::Epistemic).1, ());
    assert_eq!(up[[1, 0]], d.f[[1, 0]] + 1.7 * d.s_epi[[1, 0]]);
}

#[test]
fn count_epistemic_bounds_map_the_latent_interval_through_the_mean() {
    let d = grid();
    let z = z_crit(0.9).unwrap();
    let (lo, hi) = d.confidence_bounds(0.9, Uncertainty::Epistemic).unwrap();
    for j in 3..6 {
        let fam = d.families()[j];
        let (f, s) = (d.f[[1, j]], d.s_epi[[1, j]]);
        assert!((lo[[1, j]] - fam.mean(f - z * s)).abs() < 1e-12);
        assert!((hi[[1, j]] - fam.mean(f + z * s)).abs() < 1e-12);
    }
    let (alo, ahi) = d.confidence_bounds(0.9, Uncertainty::Aleatoric).unwrap();
    for j in 3..6 {
        assert_eq!(alo[[1, j]], alo[[1, j]].round());
        assert_eq!(ahi[[1, j]], ahi[[1, j]].round());
    }
}

#[test]
fn rescaling_divides_only_closed_form_metrics_and_their_bounds() {
    let d = grid();
    let scale = vec![2.0; d.families().len()];
    let r = d.rescaled_closed_form(&scale);
    assert_eq!(r.families()[1], Likelihood::Censored { lo: 0.0, hi: 0.5 });
    assert_eq!(r.f[[0, 0]], d.f[[0, 0]] / 2.0);
    assert_eq!(r.f[[0, 5]], d.f[[0, 5]]);
    assert_eq!(r.s_epi[[0, 4]], d.s_epi[[0, 4]]);
}

#[test]
fn construction_rejects_mismatched_shapes_and_bad_families() {
    let a = ArrayD::<f64>::zeros(IxDyn(&[2, 2]));
    assert!(ENNDistribution::new(vec![Likelihood::Gaussian], a.clone(), a.clone(), a.clone(), None).is_err());
    let bad = Likelihood::Censored { lo: 1.0, hi: 0.0 };
    assert!(ENNDistribution::new(vec![bad, Likelihood::Gaussian], a.clone(), a.clone(), a.clone(), None).is_err());
    let ok = ENNDistribution::new(vec![Likelihood::Gaussian; 2], a.clone(), a.clone(), a, None).unwrap();
    assert_eq!((ok.len(), ok.shape(), ok.is_empty(), ok.idx()), (4, &[2usize, 2][..], false, None));
    let mut batch = ENNDistribution::new(
        vec![Likelihood::Poisson],
        ArrayD::from_shape_fn(IxDyn(&[2, 3, 1]), |ix| ix[0] as f64),
        ArrayD::ones(IxDyn(&[2, 3, 1])),
        ArrayD::zeros(IxDyn(&[2, 3, 1])),
        None,
    )
    .unwrap();
    let second = batch.batch_entry(1);
    assert_eq!(second.shape(), &[3, 1]);
    batch.assign_batch_entry(0, &second);
    assert!(batch.latent_mean().iter().all(|&v| v == 1.0));
}
