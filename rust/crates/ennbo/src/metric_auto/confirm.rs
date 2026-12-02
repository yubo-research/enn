use serde::{Deserialize, Serialize};

use crate::metric_weights::Dependence;

pub(super) struct MetricFit {
    pub(super) weights: Vec<f64>,
    pub(super) gain: f64,
    pub(super) se: f64,
    pub(super) dependence: Option<Dependence>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PrevFit {
    pub(crate) z: f64,
    pub(crate) passed: Vec<bool>,
}

pub(super) fn gain_z(gain: f64, se: f64) -> f64 {
    if se > 0.0 && gain.is_finite() {
        gain / se
    } else if gain > 0.0 {
        f64::MAX
    } else if gain < 0.0 {
        f64::MIN
    } else {
        0.0
    }
}
