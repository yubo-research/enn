use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{AutoMetric, MetricCounters, MetricMethod, PrevFit};
use crate::error::ENNError;
use crate::reservoir::ReservoirState;

use crate::store_files::{
    METRIC_STATE_FILE, RESERVOIR_LIVE_FILE, RESERVOIR_ROWS_FILE, RESERVOIR_STATE_FILE,
};
use crate::store_files::{read_sidecar, write_sidecar};
pub(crate) const RESERVOIR_SAVE_PERIODS: usize = 8;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct AutoMetricState {
    seed: u64,
    capacity: usize,
    refit_growth: Option<f64>,
    next_refit: usize,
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
            refit_growth: Some(self.refit_growth),
            next_refit: self.next_refit,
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

    pub(crate) fn save_reservoir(&mut self, work_dir: &Path) -> Result<(), ENNError> {
        let rows_path = work_dir.join(RESERVOIR_ROWS_FILE);
        let staged = rows_path.with_extension("bin.tmp");
        let count = self.rows.len() * (self.rows.num_dim() + self.rows.num_outputs());
        let io_err = |e: std::io::Error| {
            ENNError::InvalidParameter(format!("{}: {e}", rows_path.display()))
        };
        let file = File::create(&staged).map_err(io_err)?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);
        w.write_all(&(self.rows.num_seen() as u64).to_le_bytes())
            .map_err(io_err)?;
        w.write_all(&(count as u64).to_le_bytes()).map_err(io_err)?;
        self.rows.write_x_to(&mut w).map_err(io_err)?;
        for v in self.rows.y() {
            w.write_all(&v.to_le_bytes()).map_err(io_err)?;
        }
        let file = w.into_inner().map_err(|e| io_err(e.into_error()))?;
        ennbo_bpann::lsm::advise::fadvise_dontneed(&file, 0, 0);
        drop(file);
        std::fs::rename(&staged, &rows_path).map_err(io_err)?;
        write_sidecar(work_dir, RESERVOIR_STATE_FILE, &self.rows.state())?;
        self.saved_seen = self.rows.num_seen();
        Ok(())
    }

    pub(crate) fn saved_reservoir_rows(
        &self,
        work_dir: &Path,
        state: &ReservoirState,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let bytes = std::fs::read(work_dir.join(RESERVOIR_ROWS_FILE)).ok()?;
        let (d, m) = (self.rows.num_dim(), self.rows.num_outputs());
        decode_rows(&bytes, state.num_seen, state.slots.len(), d, m)
    }

    pub(crate) fn saved_reservoir(
        &self,
        work_dir: &Path,
        num_rows: usize,
    ) -> Option<ReservoirState> {
        let state: ReservoirState = read_sidecar(work_dir, RESERVOIR_STATE_FILE).ok().flatten()?;
        self.rows.fits(&state, num_rows).then_some(state)
    }

    pub(crate) fn restore_reservoir(&mut self, state: &ReservoirState, x: &[f64], y: &[f64]) -> Result<(), ENNError> {
        self.rows.restore(state, x, y)?;
        self.saved_seen = state.num_seen;
        Ok(())
    }

    pub(crate) fn apply_policy(&mut self, state: &AutoMetricState) -> Result<(), ENNError> {
        self.configure(
            Some(state.refit_growth.unwrap_or(f64::INFINITY)),
            Some(state.seed),
            Some(state.capacity),
        )
    }

    pub(crate) fn replay_rows(&mut self, x: &[f64], y: &[f64], n: usize) -> Result<(), ENNError> {
        let (d, m) = (self.rows.num_dim(), self.rows.num_outputs());
        for i in 0..n {
            self.rows
                .push_row(&x[i * d..(i + 1) * d], &y[i * m..(i + 1) * m])?;
        }
        Ok(())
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
        self.next_refit = state.next_refit;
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

fn decode_rows(
    bytes: &[u8],
    num_seen: usize,
    len: usize,
    d: usize,
    m: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let count = len * (d + m);
    if bytes.len() != 8 * (2 + count) {
        return None;
    }
    let word = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap());
    if word(0) != num_seen as u64 || word(1) != count as u64 {
        return None;
    }
    let vals: Vec<f64> = (0..count).map(|i| f64::from_bits(word(2 + i))).collect();
    let (x, y) = vals.split_at(len * d);
    Some((x.to_vec(), y.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn state_round_trips_including_infinite_policy_and_gain() {
        let dir = TempDir::new().unwrap();
        let mut saved = AutoMetric::new(2, 1, vec![], 3).unwrap();
        saved
            .configure(Some(f64::INFINITY), Some(9), Some(5))
            .unwrap();
        saved.heldout_gain = Some(f64::NEG_INFINITY);
        saved.next_refit = 77;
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
        assert_eq!(restored.refit_growth, f64::INFINITY);
        assert_eq!(restored.next_refit, 77);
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

    #[test]
    fn replayed_rows_match_rows_seen_by_observe() {
        let x: Vec<f64> = (0..40).map(f64::from).collect();
        let y: Vec<f64> = (0..20).map(f64::from).collect();
        let mut live = AutoMetric::new(2, 1, vec![], 1).unwrap();
        let mut replayed = AutoMetric::new(2, 1, vec![], 1).unwrap();
        live.configure(None, None, Some(4)).ok();
        replayed.configure(None, None, Some(4)).ok();
        live.observe(&x, &y, 20).unwrap();
        replayed.replay_rows(&x, &y, 20).unwrap();
        assert_eq!(live.rows.x().unwrap(), replayed.rows.x().unwrap());
        assert_eq!(live.rows.y(), replayed.rows.y());
        assert_eq!(live.num_seen(), replayed.num_seen());
        let dir = TempDir::new().unwrap();
        let mut part = AutoMetric::new(2, 1, vec![], 1).unwrap();
        part.configure(None, None, Some(4)).ok();
        part.replay_rows(&x[..6], &y[..3], 3).unwrap();
        part.save_reservoir_if_due(dir.path()).unwrap();
        assert!(part.saved_reservoir(dir.path(), 20).is_none());
        part.replay_rows(&x[6..24], &y[3..12], 9).unwrap();
        part.save_reservoir_if_due(dir.path()).unwrap();
        assert!(part.saved_reservoir(dir.path(), 20).is_none());
        part.save_reservoir(dir.path()).unwrap();
        let mut resumed = AutoMetric::new(2, 1, vec![], 1).unwrap();
        resumed.configure(None, None, Some(4)).ok();
        assert!(resumed.saved_reservoir(dir.path(), 11).is_none());
        let state = resumed.saved_reservoir(dir.path(), 20).unwrap();
        let xs: Vec<f64> = state
            .slots
            .iter()
            .flat_map(|&i| x[2 * i..2 * i + 2].to_vec())
            .collect();
        let ys: Vec<f64> = state.slots.iter().map(|&i| y[i]).collect();
        resumed.restore_reservoir(&state, &xs, &ys).unwrap();
        resumed.replay_rows(&x[24..], &y[12..], 8).unwrap();
        assert_eq!(resumed.rows.x().unwrap(), replayed.rows.x().unwrap());
        assert_eq!(resumed.rows.y(), replayed.rows.y());
        assert_eq!(resumed.num_seen(), replayed.num_seen());
    }

    #[test]
    fn saved_rows_restore_the_sample_without_store_reads() {
        let x: Vec<f64> = (0..60).map(|v| f64::from(v) * 0.5).collect();
        let y: Vec<f64> = (0..30).map(f64::from).collect();
        let dir = TempDir::new().unwrap();
        let mut live = AutoMetric::new(2, 1, vec![], 1).unwrap();
        live.configure(None, None, Some(4)).ok();
        live.replay_rows(&x[..40], &y[..20], 20).unwrap();
        live.save_reservoir(dir.path()).unwrap();
        let mut resumed = AutoMetric::new(2, 1, vec![], 1).unwrap();
        resumed.configure(None, None, Some(4)).ok();
        let state = resumed.saved_reservoir(dir.path(), 20).unwrap();
        let (xs, ys) = resumed.saved_reservoir_rows(dir.path(), &state).unwrap();
        resumed.restore_reservoir(&state, &xs, &ys).unwrap();
        live.replay_rows(&x[40..], &y[20..], 10).unwrap();
        resumed.replay_rows(&x[40..], &y[20..], 10).unwrap();
        assert_eq!(resumed.rows.x().unwrap(), live.rows.x().unwrap());
        assert_eq!(resumed.rows.y(), live.rows.y());
        let mut stale = state.clone();
        stale.num_seen += 1;
        assert!(resumed.saved_reservoir_rows(dir.path(), &stale).is_none());
        let bytes = std::fs::read(dir.path().join(RESERVOIR_ROWS_FILE)).unwrap();
        assert!(decode_rows(&bytes[..bytes.len() - 8], 20, 4, 2, 1).is_none());
        assert!(decode_rows(&bytes, 20, 4, 1, 2).is_some());
        assert!(decode_rows(&bytes, 20, 3, 2, 1).is_none());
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
            .replacen("\"next_refit\"", "\"rebuild_drift\":0.3,\"next_refit\"", 1)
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
