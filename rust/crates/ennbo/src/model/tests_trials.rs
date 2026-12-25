use super::super::*;
use crate::params::{ENNParams, PosteriorFlags};
use crate::test_helpers::{test_model_with, TestModel};
use ndarray::{array, s, Array3, Axis};

const TRIALS: [u64; 5] = [1, 4, 9, 30, 2];

fn settings() -> Array2<f64> {
    array![[0.0], [0.2], [0.5], [0.9], [1.0]]
}

fn outcome(fam: Likelihood, setting: usize, trial: u64) -> f64 {
    let v = (setting as u64 + 2 * trial) % 3;
    match fam {
        Likelihood::Binomial { num_trials: 1 } => f64::from(v == 1),
        _ => v as f64,
    }
}

fn model_with(families: Vec<Likelihood>) -> TestModel {
    test_model_with(false, |layout| {
        EpistemicNearestNeighbors::new_empty_with_families(1, families.len(), layout, Some(families)).unwrap()
    })
}

fn separate_and_pooled(fam: Likelihood) -> (TestModel, TestModel) {
    let (mut separate, mut pooled) = (model_with(vec![fam]), model_with(vec![fam]));
    let x = settings();
    let mut sums = Array2::zeros((TRIALS.len(), 1));
    for (i, &n) in TRIALS.iter().enumerate() {
        for t in 0..n {
            let y = outcome(fam, i, t);
            sums[[i, 0]] += y;
            separate.add(&x.slice(s![i..i + 1, ..]), &array![[y]].view(), None).unwrap();
        }
    }
    let outputs = RowOutputs { y: sums.view(), yvar: None, num_trials: Some(&TRIALS) };
    pooled.add_rows(&x.view(), &outputs).unwrap();
    (separate, pooled)
}

fn count_families() -> [Likelihood; 3] {
    [Likelihood::bernoulli(), Likelihood::binomial(4).unwrap(), Likelihood::Poisson]
}

fn params(k: usize) -> ENNParams {
    ENNParams::new(k as i32, 1.3, 0.4).unwrap().with_tau(0.6).unwrap()
}

#[test]
fn a_pooled_row_has_the_posterior_of_its_trials_stored_one_by_one() {
    let x = array![[0.0], [0.1], [0.55], [1.7]];
    let flags = PosteriorFlags::new();
    for fam in count_families() {
        let (separate, pooled) = separate_and_pooled(fam);
        let a = separate.posterior(&x.view(), &params(separate.len()), &flags).unwrap();
        let b = pooled.posterior(&x.view(), &params(pooled.len()), &flags).unwrap();
        let total = crate::likelihood::Uncertainty::Total;
        for (u, v) in [(a.latent_mean().clone(), b.latent_mean().clone()), (a.latent_se(total), b.latent_se(total))] {
            let worst = (&u - &v).iter().fold(0.0f64, |acc, e| acc.max(e.abs()));
            assert!(worst < 1e-9, "{fam:?}: {u} vs {v}");
        }
    }
}

fn mean_and_covariance(draws: &Array3<f64>) -> (Array1<f64>, Array2<f64>) {
    let latent = draws.index_axis(Axis(1), 0).t().to_owned();
    let mean = latent.mean_axis(Axis(0)).unwrap();
    let centred = &latent - &mean;
    (mean, centred.t().dot(&centred) / latent.nrows() as f64)
}

#[test]
fn draws_from_pooled_rows_have_the_joint_distribution_of_separate_ones() {
    let x = array![[0.0], [0.1], [0.55], [1.7]];
    let seeds: Vec<i64> = (0..20_000).collect();
    let flags = PosteriorFlags::new();
    for fam in count_families() {
        let (separate, pooled) = separate_and_pooled(fam);
        let draws = |m: &TestModel| {
            let latent = m.posterior_function_draw_latent(&x.view(), &params(m.len()), &seeds, &flags).unwrap().0;
            mean_and_covariance(&latent.permuted_axes([1, 2, 0]))
        };
        let ((mean_a, cov_a), (mean_b, cov_b)) = (draws(&separate), draws(&pooled));
        assert!(cov_a[[0, 1]] > 0.3 * cov_a[[0, 0]], "precondition: queries are correlated, {cov_a}");
        for i in 0..x.nrows() {
            let se = (2.0 * cov_a[[i, i]] / seeds.len() as f64).sqrt();
            assert!((mean_a[i] - mean_b[i]).abs() < 5.0 * se, "{fam:?}: {mean_a} vs {mean_b}");
            for j in 0..x.nrows() {
                let se = 2.0 * (cov_a[[i, i]] * cov_a[[j, j]] / seeds.len() as f64).sqrt();
                assert!((cov_a[[i, j]] - cov_b[[i, j]]).abs() < 5.0 * se, "{fam:?}: {cov_a} vs {cov_b}");
            }
        }
    }
}

#[test]
fn leaving_out_the_nearest_leaves_out_all_of_its_trials_and_a_row_counts_once_toward_k() {
    let (_, pooled) = separate_and_pooled(Likelihood::bernoulli());
    let mut without = model_with(vec![Likelihood::bernoulli()]);
    let sums = Array2::from_shape_fn((5, 1), |(i, _)| pooled.rows().row_y(i).unwrap()[0]);
    let outputs = RowOutputs { y: sums.view(), yvar: None, num_trials: Some(&TRIALS) };
    let mut far_away_keeps_the_prior_mean = settings();
    far_away_keeps_the_prior_mean[[3, 0]] = 100.0;
    without.add_rows(&far_away_keeps_the_prior_mean.view(), &outputs).unwrap();
    let x = array![[0.9]];
    let flat_prior = ENNParams::new(2, 1.3, 0.4).unwrap();
    let flags = PosteriorFlags::new();
    let left_out = pooled.posterior(&x.view(), &flat_prior, &flags.with_exclude_nearest(true)).unwrap();
    let absent = without.posterior(&x.view(), &flat_prior, &flags).unwrap();
    assert!((left_out.latent_mean() - absent.latent_mean()).iter().all(|e| e.abs() < 1e-9), "{} vs {}", left_out.latent_mean(), absent.latent_mean());
    assert_eq!(pooled.neighbors(&x.view(), 2, true).unwrap(), array![[4, 2]]);
}

#[test]
fn a_gaussian_metric_beside_a_count_keeps_its_variances() {
    let gaussian_y = array![[1.0], [3.0], [2.0], [5.0], [4.0]];
    let gaussian_yvar = array![[0.1], [0.4], [0.2], [0.3], [0.9]];
    let (_, counts) = separate_and_pooled(Likelihood::Poisson);
    let mut gaussian = model_with(vec![Likelihood::Gaussian]);
    gaussian.add(&settings().view(), &gaussian_y.view(), Some(&gaussian_yvar.view())).unwrap();
    let mut both = model_with(vec![Likelihood::Gaussian, Likelihood::Poisson]);
    let sums = Array2::from_shape_fn((5, 1), |(i, _)| counts.rows().row_y(i).unwrap()[0]);
    let y = ndarray::concatenate![Axis(1), gaussian_y, sums];
    let zeros = Array2::zeros((5, 1));
    let yvar = ndarray::concatenate![Axis(1), gaussian_yvar, zeros];
    let outputs = |yvar| RowOutputs { y: y.view(), yvar: Some(yvar), num_trials: Some(&TRIALS) };
    let ones = Array2::ones((5, 2));
    assert!(both.add_rows(&settings().view(), &outputs(ones.view())).is_err(), "a count has no yvar");
    both.add_rows(&settings().view(), &outputs(yvar.view())).unwrap();
    let x = array![[0.3], [0.8]];
    let flags = PosteriorFlags::new();
    let post = |m: &TestModel| m.posterior(&x.view(), &params(3), &flags).unwrap().latent_mean().clone();
    let expected = ndarray::concatenate![Axis(1), post(&gaussian), post(&counts)];
    assert!((post(&both) - expected).iter().all(|e| e.abs() < 1e-9));
}

#[test]
fn sums_that_the_trials_cannot_produce_are_rejected() {
    let mut model = model_with(vec![Likelihood::bernoulli()]);
    let x = array![[0.5]];
    let mut add = |y: f64, trials: &[u64]| {
        model.add_rows(&x.view(), &RowOutputs { y: array![[y]].view(), yvar: None, num_trials: Some(trials) })
    };
    for (y, trials) in [(4.0, vec![3]), (-1.0, vec![3]), (1.5, vec![3]), (0.0, vec![0]), (1.0, vec![1, 1])] {
        assert!(add(y, &trials).is_err(), "{y} of {trials:?}");
    }
    add(3.0, &[3]).unwrap();
    let mut replace = |y: f64, trials: Option<&[u64]>| {
        model.replace_rows(&[0], &RowOutputs { y: array![[y]].view(), yvar: None, num_trials: trials })
    };
    assert!(replace(4.0, None).is_err(), "the row keeps its 3 trials");
    replace(4.0, Some(&[8])).unwrap();
    assert_eq!(model.len(), 1);
    let mut gaussian = model_with(vec![Likelihood::Gaussian]);
    let y = array![[1.0]];
    let outputs = RowOutputs { y: y.view(), yvar: None, num_trials: Some(&[2]) };
    assert!(gaussian.add_rows(&x.view(), &outputs).is_err());
}

#[test]
fn replaced_trials_equal_a_store_built_with_them_also_after_reopening() {
    let dir = tempfile::tempdir().unwrap();
    let fam = Likelihood::bernoulli();
    let layout = EnnLayout::new(dir.path(), false).unwrap();
    let mut model = EpistemicNearestNeighbors::new_empty_with_families(1, 1, layout, Some(vec![fam])).unwrap();
    let (_, pooled) = separate_and_pooled(fam);
    model.add(&settings().view(), &array![[0.0], [1.0], [0.0], [1.0], [1.0]].view(), None).unwrap();
    let sums = Array2::from_shape_fn((5, 1), |(i, _)| pooled.rows().row_y(i).unwrap()[0]);
    let outputs = RowOutputs { y: sums.view(), yvar: None, num_trials: Some(&TRIALS) };
    model.replace_rows(&[0, 1, 2, 3, 4], &outputs).unwrap();
    let x = array![[0.3], [0.8]];
    let mean = |m: &EpistemicNearestNeighbors| {
        m.posterior(&x.view(), &params(4), &PosteriorFlags::new()).unwrap().latent_mean().clone()
    };
    let expected = mean(&pooled);
    assert!((mean(&model) - &expected).iter().all(|e| e.abs() < 1e-9));
    drop(model);
    for lose_moments in [false, true] {
        if lose_moments {
            std::fs::remove_file(dir.path().join(crate::store_files::Y_MOMENTS_FILE)).unwrap();
        }
        let model = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        assert!((mean(&model) - &expected).iter().all(|e| e.abs() < 1e-9), "moments lost: {lose_moments}");
    }
}

#[test]
fn fits_that_do_not_know_trials_refuse_pooled_rows() {
    use rand::{rngs::StdRng, SeedableRng};
    let (separate, pooled) = separate_and_pooled(Likelihood::Poisson);
    let rng = &mut StdRng::seed_from_u64(1);
    let total = crate::likelihood::Uncertainty::Total;
    let mut calibrate = |m: &TestModel| crate::surrogate_affine::fit_calibrator(m, &params(3), 5, rng, total);
    assert!(calibrate(&separate).is_ok());
    assert!(calibrate(&pooled).unwrap_err().to_string().contains("more than one trial"));
    let search = crate::fit_samples::test_search(2, 2, false);
    let mut ask = |m: &TestModel| crate::fitter::ENNFitter::new(2).ask(m, &search, None, rng);
    assert!(ask(&separate).is_ok());
    assert!(ask(&pooled).unwrap_err().to_string().contains("more than one trial"));
}

#[test]
fn the_metric_is_learned_from_outcomes_per_trial() {
    let y = array![[6.0, 6.0], [4.0, 4.0]];
    let families = [Likelihood::Poisson, Likelihood::Gaussian];
    let rates = |trials| super::outcomes_per_trial(&families, &y.view(), trials);
    assert_eq!(rates(Some(&[3, 1])), Some(array![[2.0, 6.0], [4.0, 4.0]]));
    assert_eq!(rates(Some(&[1, 1])), None);
    assert_eq!(rates(None), None);
}
