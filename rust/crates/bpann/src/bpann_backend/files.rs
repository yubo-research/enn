use std::fs;
use std::path::PathBuf;

use crate::error::BpannError;
use crate::io_pacer::IoPacer;
use crate::observation::{self as obs, INDEX_BACKEND};

pub(crate) struct StoreFiles {
    pub(crate) work_dir: PathBuf,
    lock: fs::File,
    num_obs_counter: obs::NumObsCounter,
    pub(super) io_pacer: Option<IoPacer>,
}

impl StoreFiles {
    pub(super) fn open(work_dir: PathBuf) -> Result<Self, BpannError> {
        fs::create_dir_all(&work_dir).map_err(|e| crate::error::io_err_at(&work_dir, e))?;
        let lock = crate::store_file::bpann_lock_store(&work_dir)?;
        obs::bpann_validate_index_backend(&work_dir, INDEX_BACKEND)?;
        let num_obs_counter = obs::NumObsCounter::open(&work_dir)?;
        Ok(Self { work_dir, lock, num_obs_counter, io_pacer: None })
    }

    pub(super) fn still_present(&self) -> bool {
        crate::store_file::bpann_store_still_present(&self.work_dir, &self.lock)
    }

    pub(super) fn count_rows(&mut self, num_rows: usize) {
        self.num_obs_counter.set(num_rows);
    }
}
