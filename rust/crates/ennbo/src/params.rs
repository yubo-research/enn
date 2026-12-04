use std::sync::Arc;
use thiserror::Error;

use crate::calibration::AffineCalibrator;

pub const MIN_PRIOR_PRECISION: f64 = 0.01;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum ParamsError {
    #[error("k_num_neighbors must be > 0, got {0}")]
    InvalidK(i32),
    #[error("epistemic_variance_scale must be >= 0 and finite, got {0}")]
    InvalidEpistemicVariance(f64),
    #[error("aleatoric_variance_scale must be >= 0 and finite, got {0}")]
    InvalidAleatoricVariance(f64),
    #[error("tau (prior precision) must be >= 0 and finite, got {0}")]
    InvalidTau(f64),
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ENNParams {
    pub k_num_neighbors: i32,
    #[serde(with = "crate::exact")]
    pub epistemic_variance_scale: f64,
    #[serde(with = "crate::exact")]
    pub aleatoric_variance_scale: f64,
    #[serde(with = "crate::exact", default)]
    pub tau: f64,
    #[serde(with = "crate::exact")]
    pub calibrator: Option<Arc<AffineCalibrator>>,
}

impl ENNParams {
    pub fn new(
        k_num_neighbors: i32,
        epistemic_variance_scale: f64,
        aleatoric_variance_scale: f64,
    ) -> Result<Self, ParamsError> {
        if k_num_neighbors <= 0 {
            return Err(ParamsError::InvalidK(k_num_neighbors));
        }

        if !epistemic_variance_scale.is_finite() || epistemic_variance_scale < 0.0 {
            return Err(ParamsError::InvalidEpistemicVariance(
                epistemic_variance_scale,
            ));
        }

        if !aleatoric_variance_scale.is_finite() || aleatoric_variance_scale < 0.0 {
            return Err(ParamsError::InvalidAleatoricVariance(
                aleatoric_variance_scale,
            ));
        }

        Ok(Self {
            k_num_neighbors,
            epistemic_variance_scale,
            aleatoric_variance_scale,
            tau: 0.0,
            calibrator: None,
        })
    }

    pub fn with_tau(mut self, tau: f64) -> Result<Self, ParamsError> {
        if !tau.is_finite() || tau < 0.0 {
            return Err(ParamsError::InvalidTau(tau));
        }
        self.tau = tau;
        Ok(self)
    }

    #[inline]
    pub fn neighbor_weight(&self, d2: f64, var_y: f64) -> f64 {
        if d2.is_infinite() {
            return 0.0;
        }
        1.0 / (crate::error::EPS_VAR
            + self.epistemic_variance_scale * d2
            + self.aleatoric_variance_scale
            + var_y)
    }

    pub fn prior_precision(&self) -> f64 {
        self.tau.max(MIN_PRIOR_PRECISION)
    }

    pub fn with_calibrator(mut self, calibrator: Option<Arc<AffineCalibrator>>) -> Self {
        self.calibrator = calibrator;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PosteriorFlags {
    pub exclude_nearest: bool,
}

impl PosteriorFlags {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_exclude_nearest(mut self, value: bool) -> Self {
        self.exclude_nearest = value;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn neighbor_weight_is_the_inverse_of_epistemic_plus_aleatoric_plus_observation_variance() {
        let p = ENNParams::new(5, 2.0, 1.0).unwrap();
        assert!((p.neighbor_weight(0.0, 0.0) - 1.0).abs() < 1e-8);
        assert!((p.neighbor_weight(1.5, 0.0) - 0.25).abs() < 1e-8);
        assert!((p.neighbor_weight(1.5, 1.0) - 0.2).abs() < 1e-8);
        let zero = ENNParams::new(5, 0.0, 0.0).unwrap();
        assert!(zero.neighbor_weight(0.0, 0.0).is_finite());
    }

    #[test]
    fn test_enn_params_valid() {
        let params = ENNParams::new(5, 1.0, 0.1).unwrap();
        assert_eq!(params.k_num_neighbors, 5);
        assert_eq!(params.epistemic_variance_scale, 1.0);
        assert_eq!(params.aleatoric_variance_scale, 0.1);
        assert_eq!(params.tau, 0.0);
    }

    #[test]
    fn test_enn_params_tau_default_validation_and_legacy_serde() {
        let params = ENNParams::new(5, 1.0, 0.1).unwrap();
        assert_eq!(params.clone().with_tau(2.5).unwrap().tau, 2.5);
        assert_eq!(params.clone().with_tau(0.0).unwrap().tau, 0.0);
        for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                params.clone().with_tau(bad),
                Err(ParamsError::InvalidTau(_))
            ));
        }
        let cal = AffineCalibrator::from_coefficients(
            array![1.0].view(),
            array![0.0].view(),
            array![0.0].view(),
        )
        .unwrap();
        let stored = params
            .clone()
            .with_tau(0.3)
            .unwrap()
            .with_calibrator(Some(Arc::new(cal)));
        let text = toml::to_string(&stored).unwrap();
        let back: ENNParams = toml::from_str(&text).unwrap();
        assert_eq!(back, stored);
        let stripped: String = text
            .lines()
            .filter(|l| !l.starts_with("tau"))
            .collect::<Vec<_>>()
            .join("\n");
        let legacy: ENNParams = toml::from_str(&stripped).unwrap();
        assert_eq!(legacy.tau, 0.0);
    }

    #[test]
    fn test_enn_params_invalid_k() {
        assert!(matches!(
            ENNParams::new(0, 1.0, 0.1),
            Err(ParamsError::InvalidK(0))
        ));
        assert!(matches!(
            ENNParams::new(-1, 1.0, 0.1),
            Err(ParamsError::InvalidK(-1))
        ));
    }

    #[test]
    fn test_enn_params_invalid_epistemic() {
        assert!(matches!(
            ENNParams::new(5, -1.0, 0.1),
            Err(ParamsError::InvalidEpistemicVariance(-1.0))
        ));
        assert!(matches!(
            ENNParams::new(5, f64::NAN, 0.1),
            Err(ParamsError::InvalidEpistemicVariance(_))
        ));
        assert!(matches!(
            ENNParams::new(5, f64::INFINITY, 0.1),
            Err(ParamsError::InvalidEpistemicVariance(_))
        ));
    }

    #[test]
    fn test_enn_params_invalid_aleatoric() {
        assert!(matches!(
            ENNParams::new(5, 1.0, -0.1),
            Err(ParamsError::InvalidAleatoricVariance(-0.1))
        ));
    }

    #[test]
    fn test_posterior_flags_default() {
        let flags = PosteriorFlags::new();
        assert!(!flags.exclude_nearest);
    }

    #[test]
    fn test_posterior_flags_builder() {
        let flags = PosteriorFlags::new().with_exclude_nearest(true);
        assert!(flags.exclude_nearest);
    }
}
