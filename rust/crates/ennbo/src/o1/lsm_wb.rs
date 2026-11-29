use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::lsh::io_error;
use crate::error::ENNError;

pub(crate) static SYNC_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn sync(file: &File) -> Result<(), ENNError> {
    let t0 = Instant::now();
    let r = file.sync_data().map_err(io_error);
    SYNC_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}
