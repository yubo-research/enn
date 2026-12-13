use serde::{Deserialize, Serialize};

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
