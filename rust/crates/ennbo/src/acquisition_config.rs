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

pub const DEFAULT_UCB_BETA: f64 = 1.0;

impl Default for AcquisitionConfig {
    fn default() -> Self {
        AcquisitionConfig::UCB {
            beta: DEFAULT_UCB_BETA,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_acquisition_is_ucb_with_a_multiplier_of_one() {
        assert!(matches!(
            AcquisitionConfig::default(),
            AcquisitionConfig::UCB { beta: 1.0 }
        ));
    }
}
