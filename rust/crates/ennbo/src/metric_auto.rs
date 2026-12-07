use crate::error::ENNError;
use crate::metric_loo::loo_loglik_pair;
use crate::metric_sobol::MIN_DEPENDENCE_ROWS;
use crate::metric_weights::{too_few_rows, validate_tied_dims, Dependence, DEPENDENCE_FLOOR};
use crate::reservoir::RowReservoir;
use serde::{Deserialize, Serialize};

mod confirm;
mod state;
use confirm::{gain_z, MetricFit, PrevFit};
pub(crate) use state::{
    AutoMetricState, METRIC_STATE_FILE, RESERVOIR_ROWS_FILE, RESERVOIR_STATE_FILE,
};

pub const AUTO_MIN_HELDOUT_GAIN: f64 = 0.0;
pub const AUTO_SWITCH_Z: f64 = 3.0;
pub const AUTO_RESERVOIR_CAPACITY: usize = 10_000;
pub const AUTO_K: usize = 10;
pub const AUTO_REFIT_GROWTH: f64 = 1.5;
pub const AUTO_RESCALE_TOL: f64 = 0.01;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetricLearning {
    #[default]
    None,
    Auto,
}

impl MetricLearning {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "none" | "NONE" | "None" => Some(Self::None),
            "auto" | "AUTO" | "Auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

pub(crate) fn release_free_heap() {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        unsafe {
            malloc_trim(0);
        }
    }
}

pub fn auto_uses_learned_metric(heldout_gain: f64) -> bool {
    heldout_gain.is_finite() && heldout_gain > AUTO_MIN_HELDOUT_GAIN
}

pub fn auto_switches_metric(learned_now: bool, heldout_gain: f64, gain_se: f64) -> bool {
    if !heldout_gain.is_finite() {
        return learned_now;
    }
    let margin = AUTO_SWITCH_Z * gain_se.max(0.0);
    if learned_now {
        heldout_gain < AUTO_MIN_HELDOUT_GAIN - margin
    } else {
        heldout_gain > AUTO_MIN_HELDOUT_GAIN + margin
    }
}

pub fn auto_switches_confirmed(learned_now: bool, z: f64, prev_z: f64) -> bool {
    if learned_now {
        z < 0.0 && prev_z < 0.0
    } else {
        z > AUTO_SWITCH_Z && prev_z > AUTO_SWITCH_Z
    }
}

pub fn auto_weights(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    k: usize,
    tied: &[Vec<usize>],
) -> Result<(Vec<f64>, f64), ENNError> {
    auto_weights_with_error(x, n, d, y, m, k, tied).map(|(w, gain, _)| (w, gain))
}

fn paired_se(a: &[f64], b: &[f64]) -> f64 {
    let q = a.len().min(b.len());
    if q < 2 {
        return 0.0;
    }
    let diff: Vec<f64> = a.iter().zip(b).map(|(u, v)| u - v).collect();
    let mean = diff.iter().sum::<f64>() / q as f64;
    let var = diff.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (q - 1) as f64;
    (var / q as f64).sqrt()
}

pub fn auto_weights_with_error(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    k: usize,
    tied: &[Vec<usize>],
) -> Result<(Vec<f64>, f64, f64), ENNError> {
    fit_metric(x, n, d, y, m, k, tied).map(|f| (f.weights, f.gain, f.se))
}

fn fit_metric(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    k: usize,
    tied: &[Vec<usize>],
) -> Result<MetricFit, ENNError> {
    validate_tied_dims(tied, d)?;
    if too_few_rows(n) {
        return Ok(MetricFit {
            weights: vec![1.0; d],
            gain: f64::NEG_INFINITY,
            se: 0.0,
            dependence: None,
        });
    }
    let dep = Dependence::new(x, n, d, y, m, tied)?;
    let w = dep.weights(DEPENDENCE_FLOOR, None);
    if w.first().is_some_and(|&w0| w.iter().all(|&v| v == w0)) {
        return Ok(MetricFit {
            weights: w,
            gain: 0.0,
            se: 0.0,
            dependence: Some(dep),
        });
    }
    let ones = vec![1.0; d];
    let ((learned, learned_rows), (uniform, uniform_rows)) =
        loo_loglik_pair(x, (n, d), y, m, (&w, &ones), k);
    Ok(MetricFit {
        weights: w,
        gain: learned - uniform,
        se: paired_se(&learned_rows, &uniform_rows),
        dependence: Some(dep),
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricCounters {
    pub num_refits: usize,
    pub num_rescales: usize,
}

#[derive(Clone, Debug)]
pub struct MetricSnapshot {
    pub num_seen: usize,
    pub counters: MetricCounters,
    pub heldout_gain: Option<f64>,
    pub gain_se: Option<f64>,
    pub uses_learned: bool,
    pub weights: Vec<f64>,
    pub refit_seconds: f64,
}

pub struct ScaleUpdate {
    pub x_scale: Vec<f64>,
}

pub struct AutoMetric {
    rows: RowReservoir,
    tied: Vec<Vec<usize>>,
    weights: Vec<f64>,
    refit_growth: f64,
    next_refit: usize,
    pub heldout_gain: Option<f64>,
    pub gain_se: Option<f64>,
    learned: bool,
    counters: MetricCounters,
    saved_seen: usize,
    prev_fit: Option<PrevFit>,
    refit_seconds: f64,
}

impl AutoMetric {
    pub fn new(
        num_dim: usize,
        num_outputs: usize,
        tied: Vec<Vec<usize>>,
        seed: u64,
    ) -> Result<Self, ENNError> {
        if num_dim == 0 || num_outputs == 0 {
            return Err(ENNError::InvalidParameter(
                "metric learning needs a positive shape".into(),
            ));
        }
        Ok(Self {
            rows: RowReservoir::new(AUTO_RESERVOIR_CAPACITY, num_dim, num_outputs, seed)?,
            tied,
            weights: vec![1.0; num_dim],
            refit_growth: AUTO_REFIT_GROWTH,
            next_refit: MIN_DEPENDENCE_ROWS,
            heldout_gain: None,
            gain_se: None,
            learned: false,
            counters: MetricCounters::default(),
            saved_seen: 0,
            prev_fit: None,
            refit_seconds: 0.0,
        })
    }

    pub fn tied(&self) -> &[Vec<usize>] {
        &self.tied
    }

    pub fn configure(
        &mut self,
        refit_growth: Option<f64>,
        seed: Option<u64>,
        capacity: Option<usize>,
    ) -> Result<(), ENNError> {
        if let Some(growth) = refit_growth {
            if growth <= 1.0 {
                return Err(ENNError::InvalidParameter(format!(
                    "refit_growth must be > 1, got {growth}"
                )));
            }
        }
        if seed.is_some() || capacity.is_some() {
            self.rows.configure(
                seed.unwrap_or_else(|| self.rows.seed()),
                capacity.unwrap_or_else(|| self.rows.capacity()),
            )?;
        }
        if let Some(growth) = refit_growth {
            self.reschedule_refit(growth);
        }
        Ok(())
    }

    fn reschedule_refit(&mut self, growth: f64) {
        if self.counters.num_refits > 0 {
            let rescaled = (self.next_refit as f64 * growth / self.refit_growth).ceil() as usize;
            self.next_refit = rescaled.max(MIN_DEPENDENCE_ROWS);
        }
        self.refit_growth = growth;
    }

    pub fn seed(&self) -> u64 {
        self.rows.seed()
    }

    pub fn capacity(&self) -> usize {
        self.rows.capacity()
    }

    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub fn num_seen(&self) -> usize {
        self.rows.num_seen()
    }

    pub(crate) fn num_refits(&self) -> usize {
        self.counters.num_refits
    }

    pub fn snapshot(&self) -> MetricSnapshot {
        MetricSnapshot {
            num_seen: self.num_seen(),
            counters: self.counters,
            heldout_gain: self.heldout_gain,
            gain_se: self.gain_se,
            uses_learned: self.uses_learned_metric(),
            weights: self.weights.clone(),
            refit_seconds: self.refit_seconds,
        }
    }

    pub fn uses_learned_metric(&self) -> bool {
        self.learned
    }

    pub fn set_weights(&mut self, weights: &[f64]) -> Result<ScaleUpdate, ENNError> {
        if weights.len() != self.rows.num_dim()
            || !weights.iter().all(|w| w.is_finite() && *w > 0.0)
        {
            return Err(ENNError::InvalidParameter(
                "weights must be finite, > 0, and match the dimension".into(),
            ));
        }
        let x_scale: Vec<f64> = weights.iter().map(|w| 1.0 / w.sqrt()).collect();
        self.weights = weights.to_vec();
        self.counters.num_rescales += 1;
        Ok(ScaleUpdate { x_scale })
    }

    fn confirming(&self) -> Option<&PrevFit> {
        if self.num_seen() > self.rows.capacity() {
            self.prev_fit.as_ref()
        } else {
            None
        }
    }

    fn served_target(&self, fit: &MetricFit, keep: Option<&[bool]>) -> Vec<f64> {
        if !self.learned {
            return vec![1.0; self.rows.num_dim()];
        }
        match (&fit.dependence, keep) {
            (Some(dep), Some(k)) if k.iter().any(|v| *v) => dep.weights(DEPENDENCE_FLOOR, Some(k)),
            (Some(_), Some(_)) => self.weights.clone(),
            _ => fit.weights.clone(),
        }
    }

    pub fn refit(&mut self) -> Result<Option<ScaleUpdate>, ENNError> {
        let start = std::time::Instant::now();
        let out = self.refit_untimed();
        self.refit_seconds += start.elapsed().as_secs_f64();
        out
    }

    fn refit_untimed(&mut self) -> Result<Option<ScaleUpdate>, ENNError> {
        let n = self.rows.len();
        let d = self.rows.num_dim();
        let m = self.rows.num_outputs();
        let fit = self
            .rows
            .with_x_slice(|x| fit_metric(x, n, d, self.rows.y(), m, AUTO_K, &self.tied))?;
        let (gain, se) = (fit.gain, fit.se);
        self.heldout_gain = Some(gain);
        self.gain_se = Some(se);
        self.counters.num_refits += 1;
        let grown = (self.refit_growth * self.num_seen() as f64).ceil() as usize;
        self.next_refit = grown.max(MIN_DEPENDENCE_ROWS);
        let z = gain_z(gain, se);
        let passed = fit.dependence.as_ref().map(Dependence::passed);
        let keep = match (self.confirming().cloned(), &passed) {
            (Some(prev), Some(now)) => {
                if gain.is_finite() && auto_switches_confirmed(self.learned, z, prev.z) {
                    self.learned = !self.learned;
                }
                let both = now.iter().zip(&prev.passed).map(|(a, b)| *a && *b);
                Some(both.collect::<Vec<bool>>())
            }
            _ => {
                if auto_switches_metric(self.learned, gain, se) {
                    self.learned = !self.learned;
                }
                None
            }
        };
        let target = self.served_target(&fit, keep.as_deref());
        if let Some(now) = passed {
            self.prev_fit = Some(PrevFit { z, passed: now });
        }
        let change = 0.5
            * target
                .iter()
                .zip(self.weights.iter())
                .map(|(t, w)| (t / w).ln().abs())
                .fold(0.0, f64::max);
        if n >= 2048 {
            release_free_heap();
        }
        if change > AUTO_RESCALE_TOL {
            return Ok(Some(self.set_weights(&target)?));
        }
        Ok(None)
    }

    pub fn observe(
        &mut self,
        x: &[f64],
        y: &[f64],
        n: usize,
    ) -> Result<Option<ScaleUpdate>, ENNError> {
        for i in 0..n {
            let xr = &x[i * self.rows.num_dim()..(i + 1) * self.rows.num_dim()];
            let yr = &y[i * self.rows.num_outputs()..(i + 1) * self.rows.num_outputs()];
            self.rows.push_row(xr, yr);
        }
        if self.num_seen() >= self.next_refit {
            return self.refit();
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configure_updates_growth_seed_and_capacity_before_replacement() {
        let mut metric = AutoMetric::new(2, 1, vec![], 0).unwrap();
        metric
            .configure(Some(3.0), Some(7), Some(4))
            .unwrap();
        assert_eq!(metric.refit_growth, 3.0);
        assert_eq!(metric.seed(), 7);
        assert_eq!(metric.capacity(), 4);
        assert!(metric
            .configure(Some(3.0), Some(7), Some(0))
            .is_err());
        metric
            .observe(&[0.0, 1.0, 0.2, 0.3], &[0.0, 1.0], 2)
            .unwrap();
        assert!(metric
            .configure(Some(3.0), Some(7), Some(1))
            .is_err());
    }

    #[test]
    fn configure_growth_reschedules_a_pending_refit() {
        let n = 600;
        let x: Vec<f64> = (0..n * 2)
            .map(|i| ((i * 7919) % 1000) as f64 / 1000.0)
            .collect();
        let y: Vec<f64> = (0..n).map(|i| x[2 * i]).collect();
        let mut metric = AutoMetric::new(2, 1, vec![], 0).unwrap();
        metric.observe(&x, &y, n).unwrap();
        let fits = metric.counters.num_refits;
        assert!(fits >= 1);
        let pending = metric.next_refit;
        metric.configure(Some(1e12), None, None).unwrap();
        assert!(metric.next_refit > 1000 * pending);
        metric.observe(&x, &y, n).unwrap();
        assert_eq!(metric.counters.num_refits, fits);
        metric.configure(Some(2.0), None, None).unwrap();
        assert!(metric.next_refit >= MIN_DEPENDENCE_ROWS);
    }

    #[test]
    fn refit_time_accumulates_only_when_a_refit_runs() {
        let n = 300;
        let x: Vec<f64> = (0..n * 2).map(|i| ((i * 7919) % 1000) as f64 / 1000.0).collect();
        let y: Vec<f64> = (0..n).map(|i| x[2 * i]).collect();
        let mut metric = AutoMetric::new(2, 1, vec![], 0).unwrap();
        metric.observe(&x[..20], &y[..10], 10).unwrap();
        assert_eq!((metric.counters.num_refits, metric.snapshot().refit_seconds), (0, 0.0));
        metric.observe(&x, &y, n).unwrap();
        assert_eq!(metric.counters.num_refits, 1);
        let spent = metric.snapshot().refit_seconds;
        assert!(spent > 0.0);
        metric.observe(&x[..2], &y[..1], 1).unwrap();
        assert_eq!(metric.snapshot().refit_seconds, spent);
    }

    #[test]
    fn configure_leaves_omitted_fields() {
        let mut metric = AutoMetric::new(2, 1, vec![], 4).unwrap();
        let seed = metric.seed();
        let capacity = metric.capacity();
        metric.configure(Some(3.0), None, None).unwrap();
        assert_eq!(metric.refit_growth, 3.0);
        assert_eq!(metric.seed(), seed);
        assert_eq!(metric.capacity(), capacity);
        metric.configure(None, Some(seed + 1), None).unwrap();
        assert_eq!(metric.refit_growth, 3.0);
        assert_eq!(metric.seed(), seed + 1);
        assert_eq!(metric.capacity(), capacity);
    }

    #[test]
    fn auto_weights_k_changes_heldout_gain_only() {
        let n = 120;
        let d = 3;
        let mut x = vec![0.0; n * d];
        let mut y = vec![0.0; n];
        for i in 0..n {
            for j in 0..d {
                x[i * d + j] = ((i + 1) as f64 * (j + 3) as f64 * 0.017 + 0.001 * i as f64) % 1.0;
            }
            y[i] = (6.0 * std::f64::consts::PI * x[i * d]).sin() + 0.01 * x[i * d + 1];
        }
        let (w10, g10) = auto_weights(&x, n, d, &y, 1, 10, &[]).unwrap();
        let (w1, g1) = auto_weights(&x, n, d, &y, 1, 1, &[]).unwrap();
        assert_eq!(w10, w1);
        assert_ne!(g10, g1);
    }

    #[test]
    fn switching_needs_the_gain_to_clear_its_error() {
        let se = 0.02;
        let inside = 0.9 * AUTO_SWITCH_Z * se;
        let outside = 1.1 * AUTO_SWITCH_Z * se;
        assert!(!auto_switches_metric(false, inside, se));
        assert!(auto_switches_metric(false, outside, se));
        assert!(!auto_switches_metric(true, -inside, se));
        assert!(auto_switches_metric(true, -outside, se));
        assert!(!auto_switches_metric(true, outside, se));
        assert!(!auto_switches_metric(false, -outside, se));
        assert!(auto_switches_metric(true, f64::NEG_INFINITY, 0.0));
        assert!(!auto_switches_metric(false, f64::NAN, 0.0));
        assert!(auto_switches_metric(false, 1e-9, 0.0));
    }

    #[test]
    fn confirmed_switches_need_both_fits() {
        let z = AUTO_SWITCH_Z;
        assert!(auto_switches_confirmed(false, 1.1 * z, 1.1 * z));
        assert!(!auto_switches_confirmed(false, 1.1 * z, 0.9 * z));
        assert!(!auto_switches_confirmed(false, 0.9 * z, 1.1 * z));
        assert!(auto_switches_confirmed(true, -0.1, -0.1));
        assert!(!auto_switches_confirmed(true, -0.1, 0.1));
        assert!(!auto_switches_confirmed(true, 1.1 * z, 1.1 * z));
        assert_eq!(gain_z(1.0, 0.0), f64::MAX);
        assert_eq!(gain_z(-1.0, 0.0), f64::MIN);
        assert_eq!(gain_z(0.0, 0.0), 0.0);
        assert_eq!(gain_z(0.5, 0.25), 2.0);
    }

    fn one_axis_stream(n: usize, offset: usize) -> (Vec<f64>, Vec<f64>) {
        let d = 3;
        let mut x = vec![0.0; n * d];
        let mut y = vec![0.0; n];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ offset as u64;
        for i in 0..n {
            for j in 0..d {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                x[i * d + j] = (state >> 11) as f64 / (1u64 << 53) as f64;
            }
            y[i] = (2.0 * std::f64::consts::PI * x[i * d]).sin();
        }
        (x, y)
    }

    fn metric_past_capacity(prev: PrevFit, learned: bool) -> (AutoMetric, MetricFit) {
        let mut metric = AutoMetric::new(3, 1, vec![], 5).unwrap();
        metric.configure(None, None, Some(200)).unwrap();
        let (x, y) = one_axis_stream(300, 0);
        for i in 0..300 {
            metric.rows.push_row(&x[3 * i..3 * i + 3], &y[i..i + 1]);
        }
        metric.learned = learned;
        metric.prev_fit = Some(prev);
        let fit = fit_metric(metric.rows.x(), 200, 3, metric.rows.y(), 1, AUTO_K, &[]).unwrap();
        (metric, fit)
    }

    #[test]
    fn past_capacity_the_gate_waits_for_the_previous_fit() {
        let doubted = PrevFit {
            z: 0.0,
            passed: vec![true; 3],
        };
        let (mut metric, fit) = metric_past_capacity(doubted, false);
        assert!(gain_z(fit.gain, fit.se) > AUTO_SWITCH_Z);
        metric.refit().unwrap();
        assert!(!metric.uses_learned_metric());
        assert_eq!(metric.weights(), &[1.0; 3]);
        metric.refit().unwrap();
        assert!(metric.uses_learned_metric());
    }

    #[test]
    fn past_capacity_axes_need_the_previous_fit() {
        let none = PrevFit {
            z: 10.0,
            passed: vec![false; 3],
        };
        let (mut metric, _) = metric_past_capacity(none, true);
        assert!(metric.refit().unwrap().is_none());
        assert_eq!(metric.weights(), &[1.0; 3]);
        let all = PrevFit {
            z: 10.0,
            passed: vec![true; 3],
        };
        let (mut metric, fit) = metric_past_capacity(all, true);
        metric.refit().unwrap();
        assert_eq!(metric.weights(), &fit.weights[..]);
        assert_eq!(
            metric.prev_fit.as_ref().unwrap().passed,
            fit.dependence.unwrap().passed()
        );
    }

    #[test]
    fn paired_se_is_the_standard_error_of_the_differences() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [0.5, 2.5, 2.0, 4.5];
        let diff = [0.5, -0.5, 1.0, -0.5];
        let mean = diff.iter().sum::<f64>() / 4.0;
        let var = diff.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 3.0;
        assert!((paired_se(&a, &b) - (var / 4.0_f64).sqrt()).abs() < 1e-15);
        assert_eq!(paired_se(&a[..1], &b[..1]), 0.0);
        assert_eq!(paired_se(&a, &a), 0.0);
    }

    #[test]
    fn weights_with_error_match_the_plain_gain() {
        let n = 300;
        let d = 3;
        let x: Vec<f64> = (0..n * d)
            .map(|i| ((i * 7919) % 1009) as f64 / 1009.0)
            .collect();
        let y: Vec<f64> = (0..n).map(|i| (5.0 * x[i * d]).sin()).collect();
        let (w, gain) = auto_weights(&x, n, d, &y, 1, 10, &[]).unwrap();
        let (w2, gain2, se) = auto_weights_with_error(&x, n, d, &y, 1, 10, &[]).unwrap();
        assert_eq!(w, w2);
        assert_eq!(gain, gain2);
        assert!(se.is_finite() && se > 0.0);
    }

    #[test]
    fn fit_metric_uniform_weights_short_circuits_zero_gain() {
        let (n, d) = (120, 4);
        let mut x = vec![0.0; n * d];
        for i in 0..n {
            let v = (i % 10) as f64;
            for j in 0..d {
                x[i * d + j] = v;
            }
        }
        let y: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let (w, gain, se) = auto_weights_with_error(&x, n, d, &y, 1, 10, &[]).unwrap();
        assert!(w.iter().all(|&v| v == w[0]));
        assert_eq!((gain, se), (0.0, 0.0));
    }
}
