use std::path::PathBuf;

use super::durable_sync::BackgroundSync;
use crate::input_history_disk::DiskInputs;

pub(super) struct RunStore {
    pub(super) work_dir: PathBuf,
    pub(super) observations: Option<DiskInputs>,
    pub(super) sync: BackgroundSync,
}

impl RunStore {
    pub(super) fn new(work_dir: PathBuf, state_file: &'static str) -> Self {
        Self {
            sync: BackgroundSync::for_work_dir(work_dir.clone(), state_file),
            work_dir,
            observations: None,
        }
    }
}
