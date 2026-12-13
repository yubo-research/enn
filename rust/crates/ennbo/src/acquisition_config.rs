#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum AcquisitionConfig {
    UCB {
        #[serde(with = "crate::exact")]
        beta: f64,
    },
    Thompson,
    Random,
    Pareto,
}

pub const DEFAULT_UCB_BETA: f64 = 2.0;

impl Default for AcquisitionConfig {
    fn default() -> Self {
        AcquisitionConfig::UCB {
            beta: DEFAULT_UCB_BETA,
        }
    }
}
