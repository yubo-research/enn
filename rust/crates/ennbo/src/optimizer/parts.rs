use std::path::PathBuf;

use ndarray::Array1;
use serde::{Deserialize, Serialize};

use super::durable_sync::BackgroundSync;
use crate::input_history_disk::DiskInputs;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct BestObservation {
    #[serde(with = "crate::exact")]
    pub(super) x_unit: Array1<f64>,
    #[serde(with = "crate::exact")]
    pub(super) y: Array1<f64>,
}

pub(super) struct RunStore {
    pub(super) work_dir: PathBuf,
    pub(super) observations: Option<DiskInputs>,
    pub(super) sync: BackgroundSync,
}
