use crate::config::{turbo_enn_config, AcquisitionConfig, InitStrategy, SurrogateConfig};
use crate::fit_samples::FitSamples;
use crate::layout::EnnLayout;
use crate::optimizer::Optimizer;
use crate::params::ENNParams;
use crate::strategy::Strategy;
use crate::surrogate::{ENNSurrogate, ENNSurrogateConfig, Surrogate};
use crate::surrogate_state::BULK_DISK_TELL_SKIP_FIT_ROWS;
use ndarray::{array, Array2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

const ROWS: usize = 24;

struct Run {
    optimizer: Optimizer,
    _dir: TempDir,
}

impl Run {
    fn new(fit_samples: FitSamples, acquisition: AcquisitionConfig, strategy: Strategy) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut config = turbo_enn_config(EnnLayout::new(dir.path(), false).unwrap());
        config.acquisition = acquisition;
        if let SurrogateConfig::ENN(enn) = &mut config.surrogate {
            enn.fit_samples = fit_samples;
        }
        let bounds = array![[0.0, 1.0], [0.0, 1.0]];
        let mut rng = StdRng::seed_from_u64(3);
        let optimizer = Optimizer::new_with_strategy(bounds, config, strategy, &mut rng).unwrap();
        Self { optimizer, _dir: dir }
    }

    fn tell(&mut self, rows: usize) {
        let (x, y) = data(rows, 17);
        self.optimizer.tell(&x.view(), &y.view(), None).unwrap();
    }

    fn scales(&self) -> Option<ENNParams> {
        let surrogate = self.optimizer.surrogate().unwrap();
        surrogate.durable_state().unwrap().and_then(|s| s.params)
    }

    fn changes_over_asks(&mut self, asks: usize) -> usize {
        let mut changes = 0;
        for _ in 0..asks {
            let before = self.scales();
            self.optimizer.ask(1).unwrap();
            changes += usize::from(self.scales() != before);
        }
        changes
    }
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

#[test]
fn model_based_asks_keep_tuning_the_scales() {
    let mut run = Run::new(searched(), AcquisitionConfig::Pareto, Strategy::turbo());
    run.tell(ROWS);
    assert!(run.changes_over_asks(20) >= 2, "the scales stayed at their first fit");
    let telemetry = run.optimizer.telemetry();
    assert!(telemetry.dt_tune > 0.0 && telemetry.dt_tune < telemetry.dt_gen);
}

#[test]
fn tells_after_the_first_leave_the_scales_alone() {
    let mut run = Run::new(searched(), AcquisitionConfig::Pareto, Strategy::turbo());
    run.tell(ROWS);
    let first = run.scales();
    assert!(first.is_some());
    for _ in 0..10 {
        run.tell(1);
        assert_eq!(run.scales(), first);
    }
}

#[test]
fn asks_that_ignore_the_scales_do_not_tune_them() {
    let init = Strategy::init(InitStrategy::LHD, 10 * ROWS);
    let mut initial_design = Run::new(searched(), AcquisitionConfig::Pareto, init);
    let mut random = Run::new(searched(), AcquisitionConfig::Random, Strategy::turbo());
    for run in [&mut initial_design, &mut random] {
        run.tell(ROWS);
        assert_eq!(run.changes_over_asks(20), 0);
        assert_eq!(run.optimizer.telemetry().dt_tune, 0.0);
    }
}

#[test]
fn an_ask_without_observations_has_nothing_to_tune() {
    let mut run = Run::new(searched(), AcquisitionConfig::Random, Strategy::turbo());
    let surrogate = run.optimizer.surrogate_mut().unwrap();
    surrogate.tune(&mut StdRng::seed_from_u64(0)).unwrap();
    assert!(run.scales().is_none());
}

#[test]
fn a_large_first_tell_is_tuned_by_the_next_ask() {
    let mut run = Run::new(searched(), AcquisitionConfig::Pareto, Strategy::turbo());
    run.tell(BULK_DISK_TELL_SKIP_FIT_ROWS);
    assert!(run.scales().is_none(), "precondition: a bulk tell is not searched");
    run.optimizer.ask(1).unwrap();
    assert!(run.scales().is_some());
}

fn surrogate_with_rows(fit_samples: FitSamples, dir: &TempDir) -> ENNSurrogate {
    let layout = EnnLayout::new(dir.path(), false).unwrap();
    let mut surrogate = ENNSurrogate::new(ENNSurrogateConfig {
        fit_samples,
        ..ENNSurrogateConfig::new(layout)
    });
    let (x, y) = data(ROWS, 17);
    surrogate
        .fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(1))
        .unwrap();
    surrogate
}

#[test]
fn tuning_never_accepts_scales_that_fit_the_compared_rows_worse() {
    let dir = tempfile::tempdir().unwrap();
    let compare_all_rows = FitSamples::draw(ROWS, 4).unwrap();
    let mut surrogate = surrogate_with_rows(compare_all_rows, &dir);
    let loglik = |s: &ENNSurrogate| {
        let model = s.model().unwrap();
        let params = [s.params().unwrap().clone()];
        let y_scale = Some(model.y_scale().view());
        let mut unused = StdRng::seed_from_u64(0);
        crate::fit::subsample_loglik_model(model, &params, ROWS, &mut unused, y_scale.as_ref())
            .unwrap()[0]
    };
    let mut rng = StdRng::seed_from_u64(2);
    let first = loglik(&surrogate);
    let mut current = first;
    for _ in 0..30 {
        let before = surrogate.params().cloned();
        surrogate.tune(&mut rng).unwrap();
        let tuned = loglik(&surrogate);
        assert!(tuned >= current, "{tuned} < {current}");
        assert!(tuned > current || surrogate.params().cloned() == before);
        current = tuned;
    }
    assert!(current > first, "no better scales were ever accepted");
}

#[test]
fn frozen_scales_are_not_tuned_and_use_no_random_numbers() {
    let dir = tempfile::tempdir().unwrap();
    let mut surrogate = surrogate_with_rows(FitSamples::Frozen, &dir);
    let before = surrogate.params().cloned();
    let mut rng = StdRng::seed_from_u64(9);
    surrogate.tune(&mut rng).unwrap();
    assert_eq!(surrogate.params().cloned(), before);
    assert_eq!(rng.next_u64(), StdRng::seed_from_u64(9).next_u64());
}
