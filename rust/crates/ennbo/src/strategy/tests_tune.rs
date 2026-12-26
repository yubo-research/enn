use crate::config::{turbo_enn_config, AcquisitionConfig, InitStrategy, SurrogateConfig};
use crate::fit_samples::FitSamples;
use crate::fit_schedule::FitSchedule;
use crate::fitter::ENNFitter;
use crate::layout::EnnLayout;
use crate::model::EpistemicNearestNeighbors;
use crate::optimizer::Optimizer;
use crate::params::ENNParams;
use crate::strategy::Strategy;
use crate::trust_region_config::TrustRegionConfig;
use crate::surrogate::{ENNSurrogate, ENNSurrogateConfig, Surrogate};
use crate::surrogate_state::{SurrogateState, BULK_APPEND_ROWS};
use ndarray::{array, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

const ROWS: usize = 24;

struct Run {
    optimizer: Optimizer,
    told: usize,
    _dir: TempDir,
}

impl Run {
    fn new(fit_samples: FitSamples, acquisition: AcquisitionConfig, strategy: Strategy) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut config = turbo_enn_config(EnnLayout::new(dir.path(), false).unwrap());
        config.acquisition = acquisition;
        // A trust-region restart would delete the rows.
        config.trust_region = TrustRegionConfig::Global;
        if let SurrogateConfig::ENN(enn) = &mut config.surrogate {
            enn.fit_samples = fit_samples;
        }
        let bounds = array![[0.0, 1.0], [0.0, 1.0]];
        let mut rng = StdRng::seed_from_u64(3);
        let optimizer = Optimizer::new_with_strategy(bounds, config, strategy, &mut rng).unwrap();
        Self { optimizer, told: 0, _dir: dir }
    }

    fn tell(&mut self, rows: usize) {
        let (x, y) = data(rows, 17 + self.told as u64);
        self.optimizer.tell(&x.view(), &y.view(), None).unwrap();
        self.told += rows;
    }

    fn state(&self) -> SurrogateState {
        let surrogate = self.optimizer.surrogate().unwrap();
        surrogate.durable_state().unwrap().unwrap_or_default()
    }

    fn fits_during(&mut self, query: impl FnOnce(&mut Optimizer)) -> bool {
        let before = self.state().fit_schedule;
        query(&mut self.optimizer);
        self.state().fit_schedule != before
    }
}

fn ask(optimizer: &mut Optimizer) {
    optimizer.ask(1).unwrap();
}

fn predict(optimizer: &mut Optimizer) {
    optimizer.posterior_mu(&array![[0.3, 0.6]].view()).unwrap();
}

fn data(rows: usize, seed: u64) -> (Array2<f64>, Array2<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut unit = || (rng.next_u32() as f64) / (u32::MAX as f64);
    let x = Array2::from_shape_simple_fn((rows, 2), &mut unit);
    let y = Array2::from_shape_fn((rows, 1), |(i, _)| {
        (5.0 * x[[i, 0]]).sin() + x[[i, 1]] + 0.1 * unit()
    });
    (x, y)
}

fn searched() -> FitSamples {
    FitSamples::draw(5, 10).unwrap()
}

fn fitted_at(query: impl Fn(&mut Optimizer), tells: &[usize]) -> Vec<usize> {
    let mut run = Run::new(searched(), AcquisitionConfig::Pareto, Strategy::turbo());
    let mut fitted = Vec::new();
    for &rows in tells {
        run.tell(rows);
        if run.fits_during(&query) {
            fitted.push(run.told);
        }
    }
    fitted
}

#[test]
fn asks_predictions_and_the_standalone_fitter_follow_the_same_rule() {
    let tells = [1, 1, 22, 74, 1, 1, 28, 1, 40];
    let expected = [1, 2, 24, 98, 99, 100, 169];
    assert_eq!(fitted_at(ask, &tells), expected);
    assert_eq!(fitted_at(predict, &tells), expected);

    let dir = tempfile::tempdir().unwrap();
    let layout = EnnLayout::new(dir.path(), false).unwrap();
    let mut model = EpistemicNearestNeighbors::new_empty(2, 1, layout).unwrap();
    let mut fitter = ENNFitter::new(10);
    let search = searched().search().unwrap();
    let mut rng = StdRng::seed_from_u64(1);
    let mut fitted = Vec::new();
    for rows in tells {
        let (x, y) = data(rows, 17 + model.len() as u64);
        model.add(&x.view(), &y.view(), None).unwrap();
        let before = fitter.schedule().clone();
        fitter.ask(&model, &search, None, &mut rng).unwrap();
        if *fitter.schedule() != before {
            fitted.push(model.len());
        }
    }
    assert_eq!(fitted, expected);
}

#[test]
fn a_tell_only_marks_the_fit_as_out_of_date() {
    for rows in [ROWS, BULK_APPEND_ROWS] {
        let mut run = Run::new(searched(), AcquisitionConfig::Pareto, Strategy::turbo());
        assert!(!run.fits_during(|o| {
            let (x, y) = data(rows, 17);
            o.tell(&x.view(), &y.view(), None).unwrap();
        }));
        assert!(run.state().params.is_none());
        assert!(run.fits_during(ask), "{rows} rows");
        assert!(run.state().params.is_some());
        assert!(!run.fits_during(ask) && !run.fits_during(predict), "no new rows");
    }
}

#[test]
fn the_fit_does_not_depend_on_which_query_triggers_it() {
    let scales_after = |query: fn(&mut Optimizer)| {
        let mut run = Run::new(searched(), AcquisitionConfig::Pareto, Strategy::turbo());
        run.tell(ROWS);
        query(&mut run.optimizer);
        run.state().params
    };
    assert_eq!(scales_after(ask), scales_after(predict));
}

#[test]
fn tuning_time_covers_the_queries_since_the_last_tell() {
    let mut run = Run::new(searched(), AcquisitionConfig::Pareto, Strategy::turbo());
    run.tell(ROWS);
    assert_eq!(run.optimizer.telemetry().dt_tune, 0.0);
    ask(&mut run.optimizer);
    assert!(run.optimizer.telemetry().dt_tune > 0.0);
    run.tell(1);
    assert_eq!(run.optimizer.telemetry().dt_tune, 0.0);
    predict(&mut run.optimizer);
    assert!(run.optimizer.telemetry().dt_tune > 0.0);
}

#[test]
fn asks_that_ignore_the_scales_do_not_update_the_fit() {
    let init = Strategy::init(InitStrategy::LHD, 10 * ROWS);
    let mut initial_design = Run::new(searched(), AcquisitionConfig::Pareto, init);
    let mut random = Run::new(searched(), AcquisitionConfig::Random, Strategy::turbo());
    for run in [&mut initial_design, &mut random] {
        run.tell(ROWS);
        assert!(!run.fits_during(ask));
        assert_eq!(run.optimizer.telemetry().dt_tune, 0.0);
    }
}

#[test]
fn without_observations_there_is_nothing_to_fit() {
    let mut run = Run::new(searched(), AcquisitionConfig::Random, Strategy::turbo());
    run.optimizer.surrogate_mut().unwrap().refresh_fit().unwrap();
    assert!(run.state().params.is_none());
}

fn surrogate_config(fit_samples: FitSamples, dir: &TempDir) -> ENNSurrogateConfig {
    ENNSurrogateConfig {
        fit_samples,
        ..ENNSurrogateConfig::new(EnnLayout::new(dir.path(), false).unwrap())
    }
}

fn surrogate_with_rows(fit_samples: FitSamples, dir: &TempDir) -> ENNSurrogate {
    let mut surrogate = ENNSurrogate::new(surrogate_config(fit_samples, dir));
    let (x, y) = data(ROWS, 17);
    surrogate
        .fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(1))
        .unwrap();
    surrogate
}

#[test]
fn a_fit_never_accepts_scales_that_fit_the_compared_rows_worse() {
    let dir = tempfile::tempdir().unwrap();
    let compare_all_rows = FitSamples::draw(10 * ROWS, 4).unwrap();
    let mut surrogate = surrogate_with_rows(compare_all_rows, &dir);
    surrogate.refresh_fit().unwrap();
    let loglik = |s: &ENNSurrogate, params: &ENNParams| {
        let model = s.model().unwrap();
        let y_scale = Some(model.y_scale().view());
        let mut unused = StdRng::seed_from_u64(0);
        let params = [params.clone()];
        crate::fit::subsample_loglik_model(model, &params, 10 * ROWS, &mut unused, y_scale.as_ref())
            .unwrap()[0]
    };
    let mut rng = StdRng::seed_from_u64(2);
    let mut changes = 0;
    for step in 0..30 {
        let before = surrogate.params().unwrap().clone();
        let (x, y) = data(1, 100 + step);
        surrogate.fit_append(&x.view(), &y.view(), None, &mut rng).unwrap();
        surrogate.refresh_fit().unwrap();
        let now = surrogate.params().unwrap();
        assert!(loglik(&surrogate, now) >= loglik(&surrogate, &before));
        changes += usize::from(*now != before);
    }
    assert!(changes > 0, "no better scales were ever accepted");
}

#[test]
fn a_reopened_surrogate_fits_exactly_like_an_uninterrupted_one() {
    let dirs = [tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap()];
    let mut kept = surrogate_with_rows(searched(), &dirs[0]);
    let mut reopened = surrogate_with_rows(searched(), &dirs[1]);
    let schedule = |s: &ENNSurrogate| s.durable_state().unwrap().unwrap().fit_schedule;
    let mut fits = 0;
    for (step, rows) in [30, 60, 5, 40].into_iter().enumerate() {
        let (x, y) = data(rows, step as u64);
        for s in [&mut kept, &mut reopened] {
            let mut rng = StdRng::seed_from_u64(step as u64);
            s.fit_append(&x.view(), &y.view(), None, &mut rng).unwrap();
        }
        for query in 0..2 {
            let saved = reopened.durable_state().unwrap();
            reopened.flush_rows().unwrap();
            drop(reopened);
            reopened = ENNSurrogate::new(surrogate_config(searched(), &dirs[1]));
            reopened.restore_state(saved).unwrap();
            let before = schedule(&kept);
            kept.refresh_fit().unwrap();
            reopened.refresh_fit().unwrap();
            assert_eq!(schedule(&reopened), schedule(&kept), "step {step}, query {query}");
            assert_eq!(reopened.params(), kept.params(), "step {step}, query {query}");
            fits += usize::from(schedule(&kept) != before);
        }
    }
    assert_eq!(fits, 3, "due at 54, 114 and 159 rows, not at 119");
}

#[test]
fn frozen_scales_are_never_fitted() {
    let dir = tempfile::tempdir().unwrap();
    let mut surrogate = surrogate_with_rows(FitSamples::Frozen, &dir);
    let before = surrogate.params().cloned();
    surrogate.refresh_fit().unwrap();
    assert_eq!(surrogate.params().cloned(), before);
    assert_eq!(surrogate.durable_state().unwrap().unwrap().fit_schedule, FitSchedule::default());
}
