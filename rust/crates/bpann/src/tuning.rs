use std::sync::RwLock;

pub const DEFAULT_PENDING_FLUSH_THRESHOLD: usize = 250;

pub const DEFAULT_PENDING_HARD_FLUSH_THRESHOLD: usize = 3000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BpannTuning {
    pub pending_flush_threshold: usize,
    pub pending_hard_flush_threshold: usize,
    pub io_pace_bytes_per_s: u64,
}

impl Default for BpannTuning {
    fn default() -> Self {
        Self {
            pending_flush_threshold: DEFAULT_PENDING_FLUSH_THRESHOLD,
            pending_hard_flush_threshold: DEFAULT_PENDING_HARD_FLUSH_THRESHOLD,
            io_pace_bytes_per_s: 0,
        }
    }
}

impl BpannTuning {
    pub fn validate(&self) -> Result<(), String> {
        if self.pending_flush_threshold == 0 {
            return Err("pending_flush_threshold must be >= 1".to_string());
        }
        if self.pending_hard_flush_threshold < self.pending_flush_threshold {
            return Err(
                "pending_hard_flush_threshold must be >= pending_flush_threshold".to_string(),
            );
        }
        Ok(())
    }
}

type TuningProvider = Box<dyn Fn() -> BpannTuning + Send + Sync>;

static TUNING_PROVIDER: RwLock<Option<TuningProvider>> = RwLock::new(None);

pub fn set_tuning_provider(provider: TuningProvider) {
    *TUNING_PROVIDER.write().expect("tuning provider lock") = Some(provider);
}

pub fn clear_tuning_provider() {
    *TUNING_PROVIDER.write().expect("tuning provider lock") = None;
}

pub fn current_tuning() -> BpannTuning {
    let tuning = if let Some(provider) = TUNING_PROVIDER
        .read()
        .expect("tuning provider lock")
        .as_ref()
    {
        provider()
    } else {
        BpannTuning::default()
    };
    if tuning.validate().is_ok() {
        tuning
    } else {
        BpannTuning::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tuning_is_valid_with_historical_thresholds() {
        let t = BpannTuning::default();
        assert!(t.validate().is_ok());
        assert_eq!(t.pending_flush_threshold, 250);
        assert_eq!(t.pending_hard_flush_threshold, 3000);
        assert_eq!(current_tuning().pending_flush_threshold, DEFAULT_PENDING_FLUSH_THRESHOLD);
    }

    #[test]
    fn fuzz_pending_flush_threshold_validation_all_seeds() {
        use rand::{RngExt, SeedableRng};
        use rand::rngs::ChaCha8Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(0x5045_4e44_u64);
        for _ in 0..64 {
            let soft = rng.random_range(0usize..10_000);
            let hard = rng.random_range(0usize..10_000);
            let t = BpannTuning {
                pending_flush_threshold: soft,
                pending_hard_flush_threshold: hard,
                ..BpannTuning::default()
            };
            let expect_ok = soft >= 1 && hard >= soft;
            assert_eq!(t.validate().is_ok(), expect_ok, "soft={soft} hard={hard}");
        }
    }

    #[test]
    fn rejects_hard_below_soft_and_zero_soft() {
        let t = BpannTuning {
            pending_flush_threshold: 500,
            pending_hard_flush_threshold: 499,
            ..BpannTuning::default()
        };
        assert!(t.validate().unwrap_err().contains("pending_hard_flush_threshold"));
        let t = BpannTuning {
            pending_flush_threshold: 0,
            pending_hard_flush_threshold: 1,
            ..BpannTuning::default()
        };
        assert!(t.validate().unwrap_err().contains("pending_flush_threshold"));
    }

    #[test]
    fn current_tuning_falls_back_on_invalid_provider() {
        set_tuning_provider(Box::new(|| BpannTuning {
            pending_flush_threshold: 0,
            pending_hard_flush_threshold: 0,
            ..BpannTuning::default()
        }));
        assert_eq!(current_tuning(), BpannTuning::default());
        clear_tuning_provider();
    }
}
