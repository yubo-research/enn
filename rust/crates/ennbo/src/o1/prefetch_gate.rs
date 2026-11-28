use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

pub(crate) static TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn gated() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("ENN_O1_PREFETCH_GATE").map_or(true, |v| v != "0"))
}

const MAX_SKIP: u32 = 64;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Gate {
    skip: u32,
    backoff: u32,
}

impl Gate {
    pub(crate) fn due(&mut self) -> bool {
        if self.skip == 0 {
            return true;
        }
        self.skip -= 1;
        TOTALS[5].fetch_add(1, Ordering::Relaxed);
        false
    }

    pub(crate) fn observe(&mut self, slow_reads: u64, rows: usize) {
        if !gated() || slow_reads * 100 >= rows as u64 {
            *self = Self::default();
            return;
        }
        self.backoff = (self.backoff * 2).clamp(1, MAX_SKIP);
        self.skip = self.backoff;
    }
}
