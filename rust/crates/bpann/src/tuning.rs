use std::sync::RwLock;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BpannTuning {
    pub io_pace_bytes_per_s: u64,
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
    TUNING_PROVIDER
        .read()
        .expect("tuning provider lock")
        .as_ref()
        .map_or_else(BpannTuning::default, |provider| provider())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_tuning_reads_provider_then_falls_back_to_default() {
        set_tuning_provider(Box::new(|| BpannTuning {
            io_pace_bytes_per_s: 7,
        }));
        assert_eq!(current_tuning().io_pace_bytes_per_s, 7);
        clear_tuning_provider();
        assert_eq!(current_tuning(), BpannTuning::default());
    }
}
