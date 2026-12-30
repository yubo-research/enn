use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::error::BpannError;

pub const DEFAULT_SHARE_OF_RAM: f64 = 0.5;
const NOT_SET: usize = 0;

static LIMIT: AtomicUsize = AtomicUsize::new(NOT_SET);
static IN_USE: AtomicUsize = AtomicUsize::new(0);

fn default_limit() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        crate::system_memory::available_ram_bytes()
            .map_or(usize::MAX, |ram| (ram as f64 * DEFAULT_SHARE_OF_RAM) as usize)
    })
}

pub fn set_memory_limit(bytes: Option<usize>) -> Result<(), BpannError> {
    if bytes == Some(NOT_SET) {
        return Err(BpannError::InvalidParameter("the memory limit must be positive".to_string()));
    }
    LIMIT.store(bytes.unwrap_or(NOT_SET), Ordering::Relaxed);
    Ok(())
}

pub fn memory_limit() -> usize {
    match LIMIT.load(Ordering::Relaxed) {
        NOT_SET => default_limit(),
        bytes => bytes,
    }
}

pub fn memory_in_use() -> usize {
    IN_USE.load(Ordering::Relaxed)
}

pub fn require_available(extra: usize) -> Result<(), BpannError> {
    match fits(memory_in_use(), extra) {
        Some(_) => Ok(()),
        None => Err(refusal(extra)),
    }
}

fn fits(in_use: usize, extra: usize) -> Option<usize> {
    in_use.checked_add(extra).filter(|&total| extra == 0 || total <= memory_limit())
}

fn refusal(extra: usize) -> BpannError {
    let mib = |bytes: usize| bytes as f64 / (1 << 20) as f64;
    BpannError::MemoryLimit(format!(
        "this needs {:.1} MiB more, but ennbo already uses {:.1} MiB of its limit of {:.1} MiB. Nothing was changed. Raise the limit with set_memory_limit, keep the rows on disk (backing_store='lsm'), or turn metric learning off (weighting=False)",
        mib(extra),
        mib(memory_in_use()),
        mib(memory_limit()),
    ))
}

#[derive(Debug, Default)]
pub struct Reservation {
    bytes: usize,
}

impl Reservation {
    pub fn new(bytes: usize) -> Result<Self, BpannError> {
        let mut reservation = Self::default();
        reservation.grow_to(bytes)?;
        Ok(reservation)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn grow_to(&mut self, bytes: usize) -> Result<(), BpannError> {
        let extra = bytes.saturating_sub(self.bytes);
        IN_USE
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |in_use| fits(in_use, extra))
            .map_err(|_| refusal(extra))?;
        self.bytes += extra;
        Ok(())
    }

    pub fn record(&mut self, bytes: usize) {
        if bytes >= self.bytes {
            IN_USE.fetch_add(bytes - self.bytes, Ordering::Relaxed);
        } else {
            IN_USE.fetch_sub(self.bytes - bytes, Ordering::Relaxed);
        }
        self.bytes = bytes;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.record(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_share_one_limit_and_give_their_bytes_back() {
        set_memory_limit(Some(1000)).unwrap();
        let mut a = Reservation::new(600).unwrap();
        let refused = Reservation::new(401).unwrap_err();
        assert!(matches!(refused, BpannError::MemoryLimit(_)), "{refused}");
        let b = Reservation::new(400).unwrap();
        assert_eq!((memory_in_use(), a.grow_to(601).is_err(), a.bytes()), (1000, true, 600));
        drop(b);
        a.grow_to(1000).unwrap();
        a.grow_to(10).unwrap();
        assert_eq!(a.bytes(), 1000, "growing never shrinks");
        a.record(1200);
        assert!(require_available(1).is_err() && require_available(0).is_ok());
        a.record(300);
        require_available(700).unwrap();
        assert!(require_available(701).is_err() && require_available(usize::MAX).is_err());
        drop(a);
        assert_eq!(memory_in_use(), 0);
    }

    #[test]
    fn the_default_limit_is_half_of_the_available_ram() {
        let half = crate::system_memory::available_ram_bytes().unwrap() / 2;
        assert_eq!(memory_limit(), half);
        set_memory_limit(Some(123)).unwrap();
        assert_eq!(memory_limit(), 123);
        assert!(set_memory_limit(Some(0)).is_err());
        assert_eq!(memory_limit(), 123, "a refused limit changes nothing");
        set_memory_limit(None).unwrap();
        assert_eq!(memory_limit(), half);
    }
}
