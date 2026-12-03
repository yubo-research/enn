use ndarray::Array1;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct BestObservation {
    #[serde(with = "crate::exact")]
    pub(super) x_unit: Array1<f64>,
    #[serde(with = "crate::exact")]
    pub(super) y: Array1<f64>,
}
