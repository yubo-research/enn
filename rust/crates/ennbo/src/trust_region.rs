use ndarray::{Array1, ArrayView1};
use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum TrustRegionError {
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("Invalid state: {0}")]
    InvalidState(String),
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TRLengthConfig {
    #[serde(with = "crate::exact")]
    pub length_init: f64,
    #[serde(with = "crate::exact")]
    pub length_min: f64,
    #[serde(with = "crate::exact")]
    pub length_max: f64,
}

impl Default for TRLengthConfig {
    fn default() -> Self {
        Self {
            length_init: 0.8,
            length_min: 0.5f64.powi(7),
            length_max: 1.6,
        }
    }
}

fn reject_length(message: String) -> crate::error::ENNError {
    crate::error::ENNError::InvalidParameter(message)
}

pub fn validate_length_overrides(
    length_init: Option<f64>,
    length_min: Option<f64>,
    length_max: Option<f64>,
) -> Result<(), crate::error::ENNError> {
    for (name, value) in [
        ("length_init", length_init),
        ("length_min", length_min),
        ("length_max", length_max),
    ] {
        if let Some(value) = value.filter(|v| *v <= 0.0) {
            return Err(reject_length(format!("{name} must be > 0, got {value}")));
        }
    }
    if let (Some(low), Some(high)) = (length_min, length_max) {
        if low >= high {
            return Err(reject_length(format!(
                "length_min must be < length_max, got {low} >= {high}"
            )));
        }
    }
    if let (Some(init), Some(high)) = (length_init, length_max) {
        if init > high {
            return Err(reject_length(format!(
                "length_init must be <= length_max, got {init} > {high}"
            )));
        }
    }
    if let (Some(low), Some(init)) = (length_min, length_init) {
        if low > init {
            return Err(reject_length(format!(
                "length_min must be <= length_init, got {low} > {init}"
            )));
        }
    }
    Ok(())
}

impl TRLengthConfig {
    pub fn new(length_init: f64, length_min: f64, length_max: f64) -> Self {
        Self {
            length_init,
            length_min,
            length_max,
        }
    }

    fn check(self) -> Result<Self, crate::error::ENNError> {
        validate_length_overrides(
            Some(self.length_init),
            Some(self.length_min),
            Some(self.length_max),
        )?;
        Ok(self)
    }

    pub fn resolve(
        length_init: Option<f64>,
        length_min: Option<f64>,
        length_max: Option<f64>,
    ) -> Result<Self, crate::error::ENNError> {
        let defaults = Self::default();
        Self {
            length_init: length_init.unwrap_or(defaults.length_init),
            length_min: length_min.unwrap_or(defaults.length_min),
            length_max: length_max.unwrap_or(defaults.length_max),
        }
        .check()
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TurboTrustRegion {
    #[serde(with = "crate::exact")]
    length: f64,
    failure_counter: i32,
    success_counter: i32,
    #[serde(with = "crate::exact")]
    best_value: f64,
    prev_num_obs: usize,
    #[serde(default)]
    obs_since_step: usize,
    success_tolerance: i32,
    num_dim: usize,
    #[serde(default = "one_arm")]
    batch_size: usize,
    config: TRLengthConfig,
}

fn one_arm() -> usize {
    1
}

impl TurboTrustRegion {
    pub fn new(num_dim: usize, config: TRLengthConfig) -> Self {
        Self {
            length: config.length_init,
            failure_counter: 0,
            success_counter: 0,
            best_value: f64::NEG_INFINITY,
            prev_num_obs: 0,
            obs_since_step: 0,
            success_tolerance: 3,
            num_dim,
            batch_size: 1,
            config,
        }
    }

    fn improvement_scale(&self) -> f64 {
        if self.best_value.is_finite() {
            self.best_value.abs()
        } else {
            0.0
        }
    }

    pub fn set_num_arms(&mut self, num_arms: usize) {
        self.batch_size = num_arms.max(1);
    }

    fn failure_tolerance(&self) -> i32 {
        let q = self.batch_size as f64;
        ((4.0_f64.max(self.num_dim as f64) / q).ceil() as i32).max(1)
    }

    pub fn length(&self) -> f64 {
        self.length
    }

    pub fn prev_num_obs(&self) -> usize {
        self.prev_num_obs
    }

    pub fn set_best_value(&mut self, value: f64) {
        self.best_value = value;
    }

    fn step(&mut self, improved: bool) {
        if improved {
            self.success_counter += 1;
            self.failure_counter = 0;
        } else {
            self.failure_counter += 1;
            self.success_counter = 0;
        }
        if self.success_counter >= self.success_tolerance {
            self.length = (self.length * 2.0).min(self.config.length_max);
            self.success_counter = 0;
        } else if self.failure_counter >= self.failure_tolerance() {
            self.length *= 0.5;
            self.failure_counter = 0;
        }
    }

    pub fn update_scalar_incumbent(
        &mut self,
        num_obs: usize,
        y_incumbent_value: f64,
        scale: f64,
    ) -> Result<bool, TrustRegionError> {
        if num_obs < self.prev_num_obs {
            return Err(TrustRegionError::InvalidState(format!(
                "num_obs went backwards: {} < {}",
                num_obs, self.prev_num_obs
            )));
        }
        let n_new = num_obs - self.prev_num_obs;
        if n_new == 0 {
            return Ok(false);
        }
        self.prev_num_obs = num_obs;
        if !self.best_value.is_finite() {
            self.best_value = y_incumbent_value;
            self.obs_since_step = 0;
            return Ok(true);
        }
        self.obs_since_step += n_new;
        if self.obs_since_step < self.batch_size {
            return Ok(false);
        }
        let num_steps = self.obs_since_step / self.batch_size;
        self.obs_since_step %= self.batch_size;
        if y_incumbent_value > self.best_value + 1e-3 * scale {
            self.step(true);
        } else {
            for _ in 0..num_steps {
                self.step(false);
            }
        }
        self.best_value = self.best_value.max(y_incumbent_value);
        Ok(true)
    }

    pub fn needs_restart(&self) -> bool {
        self.length < self.config.length_min
    }

    pub fn update_with_incumbent_new_batch(
        &mut self,
        y_new: &ArrayView1<f64>,
        num_obs: usize,
        y_incumbent_value: f64,
    ) -> Result<(), TrustRegionError> {
        let n_new = y_new.len();
        if num_obs != self.prev_num_obs + n_new {
            return Err(TrustRegionError::InvalidParameter(format!(
                "num_obs {} must equal prev_num_obs {} + y_new.len() {}",
                num_obs, self.prev_num_obs, n_new
            )));
        }
        let scale = self.improvement_scale();
        self.update_scalar_incumbent(num_obs, y_incumbent_value, scale)?;
        Ok(())
    }

    pub fn compute_bounds_1d(
        &self,
        x_center: &ArrayView1<f64>,
        lengthscales: Option<&ArrayView1<f64>>,
    ) -> (Array1<f64>, Array1<f64>) {
        let num_dim = x_center.len();
        let half_length = if let Some(ls) = lengthscales {
            ls * self.length / 2.0
        } else {
            Array1::from_elem(num_dim, self.length / 2.0)
        };

        let lb = x_center - &half_length;
        let ub = x_center + &half_length;

        let lb = lb.mapv(|v| v.clamp(0.0, 1.0));
        let ub = ub.mapv(|v| v.clamp(0.0, 1.0));

        (lb, ub)
    }

    pub fn restart(&mut self) {
        self.length = self.config.length_init;
        self.failure_counter = 0;
        self.success_counter = 0;
        self.obs_since_step = 0;
        self.best_value = f64::NEG_INFINITY;
    }

    pub fn set_prev_num_obs(&mut self, prev_num_obs: usize) {
        self.prev_num_obs = prev_num_obs;
    }

    pub fn seed_best_value(&mut self, y_prefix: &ArrayView1<f64>) {
        if !self.best_value.is_finite() {
            if let Some(best) = y_prefix.iter().copied().reduce(f64::max) {
                self.best_value = best;
            }
        }
    }

    pub fn restart_local(&mut self) {
        self.restart();
        self.prev_num_obs = 0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoTrustRegion {
    num_dim: usize,
}

impl NoTrustRegion {
    pub fn new(num_dim: usize) -> Self {
        Self { num_dim }
    }

    pub fn length(&self) -> f64 {
        1.0
    }

    pub fn needs_restart(&self) -> bool {
        false
    }

    pub fn update(&mut self, _y_new: &ArrayView1<f64>, _num_obs: usize) {}

    pub fn compute_bounds_1d(
        &self,
        _x_center: &ArrayView1<f64>,
        _lengthscales: Option<&ArrayView1<f64>>,
    ) -> (Array1<f64>, Array1<f64>) {
        let lb = Array1::zeros(self.num_dim);
        let ub = Array1::ones(self.num_dim);
        (lb, ub)
    }

    pub fn restart(&mut self) {}
}

#[cfg(test)]
mod length_override_tests {
    use super::validate_length_overrides;

    fn message(init: Option<f64>, min: Option<f64>, max: Option<f64>) -> String {
        validate_length_overrides(init, min, max)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn unset_lengths_skip_pairwise_checks() {
        assert!(validate_length_overrides(None, None, None).is_ok());
        assert!(validate_length_overrides(Some(9.0), Some(5.0), None).is_ok());
        assert!(validate_length_overrides(Some(0.5), Some(0.5), Some(1.0)).is_ok());
    }

    #[test]
    fn each_violation_names_the_offending_lengths() {
        assert!(message(Some(0.0), None, None).contains("length_init must be > 0"));
        assert!(message(None, Some(1.0), Some(1.0)).contains("length_min must be < length_max"));
        assert!(message(Some(2.0), None, Some(1.0)).contains("length_init must be <= length_max"));
        assert!(message(Some(0.1), Some(0.2), None).contains("length_min must be <= length_init"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn tell(tr: &mut TurboTrustRegion, num_new: usize, incumbent: f64) {
        let y_new = Array1::from_elem(num_new, incumbent);
        let num_obs = tr.prev_num_obs() + num_new;
        tr.update_with_incumbent_new_batch(&y_new.view(), num_obs, incumbent)
            .unwrap();
    }

    #[test]
    fn test_turbo_trust_region_creation() {
        let config = TRLengthConfig::default();
        let tr = TurboTrustRegion::new(5, config);

        assert_eq!(tr.length(), 0.8);
        assert!(!tr.needs_restart());
    }

    #[test]
    fn test_turbo_update_success() {
        let mut tr = TurboTrustRegion::new(5, TRLengthConfig::default());
        tell(&mut tr, 1, 1.0);
        assert_eq!(tr.length(), 0.8);
        for inc in [2.0, 3.0, 4.0] {
            tell(&mut tr, 1, inc);
        }
        assert_eq!(tr.length(), 1.6);
    }

    #[test]
    fn test_turbo_update_failure() {
        let mut tr = TurboTrustRegion::new(5, TRLengthConfig::default());
        tell(&mut tr, 1, 1.0);
        for _ in 0..tr.failure_tolerance() {
            tell(&mut tr, 1, 1.0);
        }
        assert_eq!(tr.length(), 0.4);
    }

    #[test]
    fn test_turbo_restart() {
        let mut tr = TurboTrustRegion::new(5, TRLengthConfig::default());
        tell(&mut tr, 1, 1.0);
        for _ in 0..10 {
            tell(&mut tr, 1, 1.0);
        }
        assert!(tr.length() < 0.8);

        tr.restart();
        assert_eq!(tr.length(), 0.8);
        assert!(!tr.needs_restart());
        assert_eq!(tr.prev_num_obs(), 11);
        tell(&mut tr, 1, -5.0);
        assert_eq!(
            tr.best_value, -5.0,
            "the first tell after restart seeds the incumbent"
        );
        assert_eq!(tr.failure_counter, 0);
    }

    #[test]
    fn test_turbo_bounds() {
        let config = TRLengthConfig::default();
        let tr = TurboTrustRegion::new(5, config);

        let center = array![0.5, 0.5, 0.5, 0.5, 0.5];
        let (lb, ub) = tr.compute_bounds_1d(&center.view(), None);

        assert!(lb.iter().all(|&v| (0.0..=1.0).contains(&v)));
        assert!(ub.iter().all(|&v| (0.0..=1.0).contains(&v)));

        for i in 0..5 {
            assert!(lb[i] < ub[i]);
        }
    }

    #[test]
    fn test_no_trust_region() {
        let tr = NoTrustRegion::new(5);

        assert_eq!(tr.length(), 1.0);
        assert!(!tr.needs_restart());

        let center = array![0.5, 0.5, 0.5, 0.5, 0.5];
        let (lb, ub) = tr.compute_bounds_1d(&center.view(), None);

        assert_eq!(lb, array![0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(ub, array![1.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_trust_region_error_display() {
        let e1 = TrustRegionError::InvalidParameter("bad param".to_string());
        let e2 = TrustRegionError::InvalidState("bad state".to_string());
        assert!(e1.to_string().contains("Invalid parameter"));
        assert!(e2.to_string().contains("Invalid state"));
    }

    #[test]
    fn improvement_bar_uses_abs_best_not_y_range() {
        let mut tr = TurboTrustRegion::new(2, TRLengthConfig::default());
        tr.seed_best_value(&array![-1000.0, 10.0].view());
        tr.set_prev_num_obs(2);
        tell(&mut tr, 1, 10.02);
        assert_eq!(
            tr.success_counter, 1,
            "a gain of 0.02 beats 0.001 * |10| and would fail a range bar near 1010"
        );
    }

    #[test]
    fn gain_below_the_abs_best_bar_counts_as_failure() {
        let mut tr = TurboTrustRegion::new(2, TRLengthConfig::default());
        tr.seed_best_value(&array![-20.0, -5.0].view());
        tr.set_prev_num_obs(2);
        tell(&mut tr, 1, -4.0);
        let length_before = tr.length();
        tell(&mut tr, 1, -3.999);
        assert_eq!(tr.length(), length_before);
        assert_eq!(tr.failure_counter, 1);
    }

    #[test]
    fn mismatched_num_obs_is_rejected() {
        let mut tr = TurboTrustRegion::new(2, TRLengthConfig::default());
        let y_new = array![1.0, 2.0];
        assert!(tr
            .update_with_incumbent_new_batch(&y_new.view(), 3, 2.0)
            .is_err());
        tell(&mut tr, 2, 2.0);
        assert!(tr.update_scalar_incumbent(1, 2.0, 0.0).is_err());
    }

    fn run_rounds(chunk: usize, round_incumbents: &[f64]) -> Vec<(f64, i32, i32)> {
        let batch = 8;
        let mut tr = TurboTrustRegion::new(4, TRLengthConfig::default());
        tr.set_num_arms(batch);
        tell(&mut tr, batch, 0.0);
        let mut prev = 0.0;
        let mut trace = Vec::new();
        for &inc in round_incumbents {
            for start in (0..batch).step_by(chunk) {
                let end = (start + chunk).min(batch);
                let partial = prev + (inc - prev) * end as f64 / batch as f64;
                tell(&mut tr, end - start, prev.max(partial));
            }
            prev = prev.max(inc);
            trace.push((tr.length(), tr.success_counter, tr.failure_counter));
        }
        trace
    }

    #[test]
    fn splitting_a_tell_does_not_change_length() {
        let rounds = [1.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0];
        let whole = run_rounds(8, &rounds);
        assert!(whole.iter().any(|t| t.0 > 0.8), "expected an expansion");
        assert!(whole.iter().any(|t| t.0 < 1.6), "expected a shrink");
        for chunk in [1, 2, 4] {
            assert_eq!(run_rounds(chunk, &rounds), whole, "chunk = {chunk}");
        }
    }

    #[test]
    fn unaligned_chunks_of_failures_match_whole_batches() {
        let rounds = [0.0; 24];
        let whole = run_rounds(8, &rounds);
        let thirds = run_rounds(3, &rounds);
        assert_eq!(thirds.last(), whole.last());
        assert!(whole.last().unwrap().0 < 0.8);
    }

    #[test]
    fn failure_tolerance_is_set_by_ask_batch_not_tell_size() {
        let mut tr = TurboTrustRegion::new(4, TRLengthConfig::default());
        tr.set_num_arms(8);
        assert_eq!(tr.failure_tolerance(), 1);
        tr.set_num_arms(1);
        assert_eq!(tr.failure_tolerance(), 4);
        tr.set_num_arms(0);
        assert_eq!(tr.failure_tolerance(), 4);
    }

    #[test]
    fn state_saved_before_observation_counting_still_loads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tr.json");
        let mut tr = TurboTrustRegion::new(4, TRLengthConfig::default());
        tr.set_num_arms(8);
        ennbo_bpann::bpann_write_json(&path, &tr).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let legacy = text
            .replace("\"obs_since_step\":0,", "")
            .replace("\"batch_size\":8,", "")
            .replacen('{', "{\"hist_ymin\":0,\"num_arms\":8,", 1);
        assert!(!legacy.contains("batch_size") && !legacy.contains("obs_since_step"));
        ennbo_bpann::bpann_replace_json_text(&path, &legacy).unwrap();
        let loaded: TurboTrustRegion = ennbo_bpann::bpann_read_json(&path).unwrap().unwrap();
        assert_eq!(loaded.batch_size, 1);
        assert_eq!(loaded.obs_since_step, 0);
        assert_eq!(loaded.length(), tr.length());
    }

    #[test]
    fn tr_length_config_new_smoke() {
        let cfg = TRLengthConfig::new(0.8, 0.1, 1.0);
        assert!(cfg.length_init > 0.0);
    }
}
