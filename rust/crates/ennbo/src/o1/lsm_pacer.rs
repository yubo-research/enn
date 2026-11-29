use std::path::PathBuf;
use std::sync::{Condvar, Mutex, MutexGuard};

use super::lsm_key::Frame;
use super::lsm_keying::Keying;
use super::lsm_run::Shape;
use crate::error::ENNError;

#[derive(Default)]
pub(crate) struct PaceState {
    pub credit: u64,
    pub used: u64,
    pub waiting: bool,
    pub done: bool,
    pub abort: bool,
}

#[derive(Default)]
pub(crate) struct Pacer {
    st: Mutex<PaceState>,
    cv: Condvar,
}

impl Pacer {
    pub(crate) fn lock(&self) -> MutexGuard<'_, PaceState> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn take(&self) -> Result<u64, ENNError> {
        let mut s = self.lock();
        while s.credit == 0 && !s.abort {
            s.waiting = true;
            self.cv.notify_all();
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.waiting = false;
        if s.abort {
            return Err(ENNError::InvalidParameter("paced build aborted".into()));
        }
        let got = std::mem::take(&mut s.credit);
        s.used = s.used.saturating_add(got);
        Ok(got)
    }

    pub(crate) fn grant(&self, rows: u64) -> Option<u64> {
        let mut s = self.lock();
        s.credit = s.credit.saturating_add(rows);
        self.cv.notify_all();
        while !(s.done || (s.waiting && s.credit == 0)) {
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.done.then_some(s.credit)
    }

    pub(crate) fn set(&self, f: impl FnOnce(&mut PaceState)) {
        f(&mut self.lock());
        self.cv.notify_all();
    }
}

pub(crate) struct PtSpec {
    pub dir: PathBuf,
    pub shape: Shape,
    pub keying: Keying,
    pub frame: Frame,
    pub axis: bool,
    pub next_tmp: u64,
}
