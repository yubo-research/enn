use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{AutoMetric, MetricCounters, MetricMethod, PrevFit};
use crate::error::ENNError;
use crate::fit_schedule::FitSchedule;
use crate::reservoir::ReservoirState;

use crate::store_files::{METRIC_STATE_FILE, RESERVOIR_LIVE_FILE, RESERVOIR_STATE_FILE};
use crate::store_files::{read_sidecar, write_sidecar};
pub(crate) const RESERVOIR_SAVE_PERIODS: usize = 8;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct AutoMetricState {
    seed: u64,
    capacity: usize,
    #[serde(default)]
    schedule: FitSchedule,
    heldout_gain: Option<f64>,
    #[serde(default)]
    method: Option<MetricMethod>,
    counters: MetricCounters,
    #[serde(default)]
    gain_se: Option<f64>,
    #[serde(default)]
    learned: Option<bool>,
    #[serde(default)]
    prev_fit: Option<PrevFit>,
    #[serde(default, with = "crate::exact")]
    weights: Option<Vec<f64>>,
}

impl AutoMetricState {
    pub(crate) fn load(work_dir: &Path) -> Result<Option<Self>, ENNError> {
        read_sidecar(work_dir, METRIC_STATE_FILE)
    }
}

impl AutoMetric {
    pub(crate) fn save_state(&self, work_dir: &Path) -> Result<(), ENNError> {
        let state = AutoMetricState {
            seed: self.seed(),
            capacity: self.capacity(),
            schedule: self.schedule.clone(),
            heldout_gain: self.heldout_gain,
            method: self.method,
            counters: self.counters,
            gain_se: self.gain_se,
            learned: Some(self.learned),
            prev_fit: self.prev_fit.clone(),
            weights: Some(self.weights.clone()),
        };
        write_sidecar(work_dir, METRIC_STATE_FILE, &state)
    }

    pub(crate) fn save_reservoir_if_due(&mut self, work_dir: &Path) -> Result<(), ENNError> {
        if self.rows.num_seen() < self.saved_seen + RESERVOIR_SAVE_PERIODS * self.rows.capacity() {
            return Ok(());
        }
        self.save_reservoir(work_dir)
    }

    pub(crate) fn attach_disk_reservoir(&mut self, work_dir: &Path) -> Result<(), ENNError> {
        self.rows.attach_disk_x(&work_dir.join(RESERVOIR_LIVE_FILE))
    }

    pub(crate) fn sample_from_store(&mut self) {
        self.rows.leave_values_in_store();
    }

    pub(crate) fn save_reservoir(&mut self, work_dir: &Path) -> Result<(), ENNError> {
        if self.saved_sample == Some(self.rows.key()) {
            return Ok(());
        }
        write_sidecar(work_dir, RESERVOIR_STATE_FILE, &self.rows.state())?;
        self.note_saved();
        Ok(())
    }

    fn note_saved(&mut self) {
        self.saved_sample = Some(self.rows.key());
        self.saved_seen = self.rows.num_seen();
    }

    pub(crate) fn resume_reservoir(&mut self, work_dir: &Path, num_rows: usize) {
        if let Some(state) = self.saved_reservoir(work_dir, num_rows) {
            self.rows.restore(&state);
            self.note_saved();
        }
        self.rows.skip_rows(num_rows - self.rows.num_seen());
    }

    fn saved_reservoir(&self, work_dir: &Path, num_rows: usize) -> Option<ReservoirState> {
        let state: ReservoirState = read_sidecar(work_dir, RESERVOIR_STATE_FILE).ok().flatten()?;
        self.rows.fits(&state, num_rows).then_some(state)
    }

    pub(crate) fn apply_policy(&mut self, state: &AutoMetricState) -> Result<(), ENNError> {
        self.configure(
            Some(state.seed),
            Some(state.capacity),
        )
    }

    pub(crate) fn restore_scale(&mut self, x_scale: &[f64], state: Option<&AutoMetricState>) {
        if let Some(weights) = state.and_then(|s| s.weights.as_ref()) {
            if crate::metric_weights::lengthscales_from_weights(weights) == x_scale {
                self.weights.clone_from(weights);
                return;
            }
        }
        self.weights = x_scale.iter().map(|s| s.powi(-2)).collect();
    }

    pub(crate) fn restore_progress(&mut self, state: AutoMetricState) {
        self.schedule = state.schedule;
        self.heldout_gain = state.heldout_gain;
        self.gain_se = state.gain_se;
        self.learned = state.learned.unwrap_or_else(|| {
            state
                .heldout_gain
                .is_some_and(super::auto_uses_learned_metric)
        });
        self.method = state.method;
        self.counters = state.counters;
        self.prev_fit = state.prev_fit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn state_round_trips_including_an_infinite_gain() {
        let dir = TempDir::new().unwrap();
        let mut saved = AutoMetric::new(2, 1, vec![], 3).unwrap();
        saved
            .configure(Some(9), Some(5))
            .unwrap();
        saved.heldout_gain = Some(f64::NEG_INFINITY);
        saved.schedule.record_fit(saved.data_version());
        saved.counters.num_refits = 4;
        let prev = PrevFit {
            z: gain_z_extreme(),
            passed: vec![true, false],
        };
        saved.prev_fit = Some(prev.clone());
        saved.save_state(dir.path()).unwrap();

        let state = AutoMetricState::load(dir.path()).unwrap().unwrap();
        let mut restored = AutoMetric::new(2, 1, vec![], 0).unwrap();
        restored.apply_policy(&state).unwrap();
        restored.restore_progress(state);
        assert_eq!(restored.seed(), 9);
        assert_eq!(restored.capacity(), 5);
        assert_ne!(restored.schedule, FitSchedule::default());
        assert_eq!(restored.schedule, saved.schedule);
        assert_eq!(restored.heldout_gain, None);
        assert_eq!(restored.counters.num_refits, 4);
        assert_eq!(restored.prev_fit, Some(prev));
    }

    fn gain_z_extreme() -> f64 {
        super::super::gain_z(1.0, 0.0)
    }

    #[test]
    fn a_store_without_state_loads_none() {
        let dir = TempDir::new().unwrap();
        assert_eq!(AutoMetricState::load(dir.path()).unwrap(), None);
    }

    fn small_sample() -> AutoMetric {
        let mut metric = AutoMetric::new(2, 1, vec![], 1).unwrap();
        metric.configure(None, Some(4)).unwrap();
        metric
    }

    #[test]
    fn a_resumed_sample_equals_the_uninterrupted_one_whatever_was_saved() {
        let x: Vec<f64> = (0..200).map(f64::from).collect();
        let y: Vec<f64> = (0..100).map(f64::from).collect();
        let mut live = small_sample();
        live.observe(&x, &y, 100).unwrap();
        for saved_at in [0, 3, 40, 100] {
            let dir = TempDir::new().unwrap();
            let mut first = small_sample();
            first.observe(&x, &y, saved_at).unwrap();
            first.save_reservoir(dir.path()).unwrap();
            let mut resumed = small_sample();
            resumed.resume_reservoir(dir.path(), 100);
            assert_eq!(resumed.rows.state(), live.rows.state(), "saved at {saved_at}");
        }
    }

    #[test]
    fn the_sample_is_saved_when_due_and_rejected_by_a_store_with_fewer_rows() {
        let dir = TempDir::new().unwrap();
        let (x, y) = (vec![0.5; 200], vec![0.5; 100]);
        let mut metric = small_sample();
        let due = RESERVOIR_SAVE_PERIODS * metric.capacity();
        metric.observe(&x, &y, due - 1).unwrap();
        metric.save_reservoir_if_due(dir.path()).unwrap();
        assert!(metric.saved_reservoir(dir.path(), due).is_none());
        metric.observe(&x, &y, 1).unwrap();
        metric.save_reservoir_if_due(dir.path()).unwrap();
        assert_eq!(metric.saved_reservoir(dir.path(), due), Some(metric.rows.state()));
        assert!(metric.saved_reservoir(dir.path(), due - 1).is_none());
        metric.configure(None, Some(5)).unwrap();
        metric.save_reservoir(dir.path()).unwrap();
        assert!(metric.saved_reservoir(dir.path(), due).is_none(), "4 slots cannot fill 5 places");
    }

    #[test]
    fn restore_scale_sets_weights() {
        let mut metric = AutoMetric::new(2, 1, vec![], 0).unwrap();
        metric.restore_scale(&[0.5, 2.0], None);
        assert_eq!(metric.weights(), &[4.0, 0.25]);
    }

    #[test]
    fn states_written_with_retired_rebuild_fields_still_load() {
        let dir = TempDir::new().unwrap();
        let metric = AutoMetric::new(2, 1, vec![], 3).unwrap();
        metric.save_state(dir.path()).unwrap();
        let path = dir.path().join(METRIC_STATE_FILE);
        let text = std::fs::read_to_string(&path).unwrap();
        let old = text
            .replacen("\"schedule\"", "\"rebuild_drift\":0.3,\"refit_growth\":1.5,\"next_refit\":150,\"schedule\"", 1)
            .replacen("\"num_rescales\"", "\"num_rebuilds\":2,\"num_rescales\"", 1);
        assert!(old.contains("rebuild_drift") && old.contains("num_rebuilds"));
        std::fs::write(&path, old).unwrap();
        let state = AutoMetricState::load(dir.path()).unwrap().unwrap();
        assert_eq!(state.seed, 3);
    }

    #[test]
    fn learned_flag_round_trips_and_old_states_fall_back_to_the_gain() {
        let dir = TempDir::new().unwrap();
        let mut saved = AutoMetric::new(2, 1, vec![], 3).unwrap();
        saved.heldout_gain = Some(-0.01);
        saved.gain_se = Some(0.02);
        saved.learned = true;
        saved.save_state(dir.path()).unwrap();
        let state = AutoMetricState::load(dir.path()).unwrap().unwrap();
        let mut restored = AutoMetric::new(2, 1, vec![], 0).unwrap();
        restored.restore_progress(state.clone());
        assert!(restored.uses_learned_metric());
        assert_eq!(restored.gain_se, Some(0.02));
        let mut old = state;
        old.learned = None;
        old.heldout_gain = Some(0.01);
        let mut reopened = AutoMetric::new(2, 1, vec![], 0).unwrap();
        reopened.restore_progress(old);
        assert!(reopened.uses_learned_metric());
    }

    #[test]
    fn restore_scale_prefers_saved_weights_that_match_the_scale() {
        let dir = TempDir::new().unwrap();
        let mut saved = AutoMetric::new(2, 1, vec![], 0).unwrap();
        let weights = [26.673_102_049_331_767, 25.195_145_741_984_98];
        assert_ne!(
            crate::metric_weights::lengthscales_from_weights(&weights)
                .iter()
                .map(|s| s.powi(-2))
                .collect::<Vec<_>>(),
            weights,
            "the scale round trip must lose bits for this test to mean anything"
        );
        saved.set_weights(&weights).unwrap();
        saved.save_state(dir.path()).unwrap();
        let state = AutoMetricState::load(dir.path()).unwrap().unwrap();
        let x_scale = crate::metric_weights::lengthscales_from_weights(&weights);

        let mut restored = AutoMetric::new(2, 1, vec![], 0).unwrap();
        restored.restore_scale(&x_scale, Some(&state));
        assert_eq!(restored.weights(), saved.weights());

        let mut stale = AutoMetric::new(2, 1, vec![], 0).unwrap();
        stale.restore_scale(&[0.5, 2.0], Some(&state));
        assert_eq!(stale.weights(), &[4.0, 0.25]);
    }
}
