use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::RngCore;

use crate::error::ENNError;
use crate::morbo_trust_region::{MorboTrustRegion, Rescalarize};
use crate::trust_region::{TrustRegionError, TurboTrustRegion};
use crate::trust_region_config::TrustRegionConfig;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum TrustRegionState {
    Turbo(TurboTrustRegion),
    Morbo(Box<MorboTrustRegion>),
    Global,
}

fn require_one_objective(columns: usize) -> Result<(), ENNError> {
    if columns != 1 {
        return Err(ENNError::InvalidParameter(format!(
            "this trust region expects 1 objective column, got {columns}"
        )));
    }
    Ok(())
}

impl TrustRegionState {
    pub fn from_config(
        num_dim: usize,
        config: &TrustRegionConfig,
        rng: &mut dyn RngCore,
    ) -> Result<Self, TrustRegionError> {
        match config {
            TrustRegionConfig::Turbo(cfg) => Ok(TrustRegionState::Turbo(TurboTrustRegion::new(
                num_dim, *cfg,
            ))),
            TrustRegionConfig::Morbo(settings) => Ok(TrustRegionState::Morbo(Box::new(
                MorboTrustRegion::new(num_dim, settings.clone(), rng)?,
            ))),
            TrustRegionConfig::Global => Ok(TrustRegionState::Global),
        }
    }

    pub fn is_morbo(&self) -> bool {
        matches!(self, TrustRegionState::Morbo(_))
    }

    pub fn morbo(&self) -> Option<&MorboTrustRegion> {
        match self {
            TrustRegionState::Morbo(m) => Some(m.as_ref()),
            _ => None,
        }
    }

    pub fn morbo_mut(&mut self) -> Option<&mut MorboTrustRegion> {
        match self {
            TrustRegionState::Morbo(m) => Some(m.as_mut()),
            _ => None,
        }
    }

    pub fn length(&self) -> f64 {
        match self {
            TrustRegionState::Turbo(t) => t.length(),
            TrustRegionState::Morbo(m) => m.as_ref().length(),
            TrustRegionState::Global => 1.0,
        }
    }

    pub fn turbo_prev_num_obs(&self) -> usize {
        match self {
            TrustRegionState::Turbo(t) => t.prev_num_obs(),
            TrustRegionState::Morbo(_) | TrustRegionState::Global => 0,
        }
    }

    pub fn set_turbo_prev_num_obs(&mut self, prev_num_obs: usize) {
        match self {
            TrustRegionState::Turbo(t) => t.set_prev_num_obs(prev_num_obs),
            TrustRegionState::Morbo(_) | TrustRegionState::Global => {}
        }
    }

    pub fn turbo_seed_scale_history(&mut self, y_prefix: &ArrayView1<f64>) {
        if let TrustRegionState::Turbo(t) = self {
            t.seed_scale_history(y_prefix);
        }
    }

    pub fn restart_local(&mut self) {
        match self {
            TrustRegionState::Turbo(t) => t.restart_local(),
            TrustRegionState::Morbo(m) => m.as_mut().restart(None),
            TrustRegionState::Global => {}
        }
    }

    pub fn set_num_arms(&mut self, num_arms: usize) {
        match self {
            TrustRegionState::Turbo(t) => t.set_num_arms(num_arms),
            TrustRegionState::Morbo(m) => m.as_mut().set_num_arms(num_arms),
            TrustRegionState::Global => {}
        }
    }

    pub fn compute_bounds_1d(
        &self,
        x_center: &ArrayView1<f64>,
        lengthscales: Option<&ArrayView1<f64>>,
    ) -> (Array1<f64>, Array1<f64>) {
        match self {
            TrustRegionState::Turbo(t) => t.compute_bounds_1d(x_center, lengthscales),
            TrustRegionState::Morbo(m) => m.as_ref().compute_bounds_1d(x_center, lengthscales),
            TrustRegionState::Global => {
                (Array1::zeros(x_center.len()), Array1::ones(x_center.len()))
            }
        }
    }

    pub fn needs_restart(&self) -> bool {
        match self {
            TrustRegionState::Turbo(t) => t.needs_restart(),
            TrustRegionState::Morbo(m) => m.as_ref().needs_restart(),
            TrustRegionState::Global => false,
        }
    }

    pub fn restart(&mut self, rng: Option<&mut dyn RngCore>) {
        match self {
            TrustRegionState::Turbo(t) => t.restart(),
            TrustRegionState::Morbo(m) => m.as_mut().restart(rng),
            TrustRegionState::Global => {}
        }
    }

    pub fn resample_on_propose(&mut self, rng: &mut dyn RngCore) {
        if let TrustRegionState::Morbo(m) = self {
            if m.as_ref().rescalarize() == Rescalarize::OnPropose {
                m.as_mut().resample_weights(rng);
            }
        }
    }

    pub fn num_metrics(&self) -> usize {
        match self {
            TrustRegionState::Turbo(_) | TrustRegionState::Global => 1,
            TrustRegionState::Morbo(m) => m.as_ref().num_metrics(),
        }
    }

    pub fn morbo_scalarize(
        &self,
        y: &ArrayView2<f64>,
        clip: bool,
    ) -> Result<Array1<f64>, TrustRegionError> {
        match self {
            TrustRegionState::Morbo(m) => m.as_ref().scalarize(y, clip),
            _ => Err(TrustRegionError::InvalidState(
                "scalarize requires Morbo trust region".to_string(),
            )),
        }
    }

    pub fn morbo_update_ranges_only(&mut self, y_new: &ArrayView2<f64>) -> Result<(), ENNError> {
        match self {
            TrustRegionState::Morbo(m) => m
                .as_mut()
                .update_ranges_incremental(y_new)
                .map_err(|e| ENNError::InvalidParameter(e.to_string())),
            _ => Err(ENNError::InvalidParameter(
                "morbo_update_ranges_only requires Morbo".to_string(),
            )),
        }
    }

    pub fn morbo_update_incumbent_only(
        &mut self,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<(), ENNError> {
        match self {
            TrustRegionState::Morbo(m) => m
                .as_mut()
                .update_incumbent_only(y_incumbent, num_obs)
                .map_err(|e| ENNError::InvalidParameter(e.to_string())),
            _ => Err(ENNError::InvalidParameter(
                "morbo_update_incumbent_only requires Morbo".to_string(),
            )),
        }
    }

    pub fn morbo_rescalarize_incumbent(&mut self, num_obs: usize) -> Result<(), ENNError> {
        match self {
            TrustRegionState::Morbo(m) => m
                .as_mut()
                .rescalarize_incumbent_under_weights(num_obs)
                .map_err(|e| ENNError::InvalidParameter(e.to_string())),
            _ => Ok(()),
        }
    }

    pub fn tell_update(
        &mut self,
        y_all: &ArrayView2<f64>,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<(), ENNError> {
        match self {
            TrustRegionState::Turbo(t) => {
                require_one_objective(y_all.ncols())?;
                if y_incumbent.len() != 1 {
                    return Err(ENNError::InvalidParameter(format!(
                        "Turbo TR expects 1 incumbent scalar, got {}",
                        y_incumbent.len()
                    )));
                }
                let y_1d = y_all.column(0);
                t.update_with_incumbent(&y_1d, num_obs, y_incumbent[0])
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))
            }
            TrustRegionState::Morbo(m) => m
                .as_mut()
                .update(&y_all.view(), y_incumbent)
                .map_err(|e| ENNError::InvalidParameter(e.to_string())),
            TrustRegionState::Global => require_one_objective(y_all.ncols()),
        }
    }

    pub fn tell_update_new_batch(
        &mut self,
        y_new: &ArrayView2<f64>,
        y_incumbent: &ArrayView1<f64>,
        num_obs: usize,
    ) -> Result<(), ENNError> {
        match self {
            TrustRegionState::Turbo(t) => {
                require_one_objective(y_new.ncols())?;
                if y_incumbent.len() != 1 {
                    return Err(ENNError::InvalidParameter(format!(
                        "Turbo TR expects 1 incumbent scalar, got {}",
                        y_incumbent.len()
                    )));
                }
                let y_1d = y_new.column(0);
                t.update_with_incumbent_new_batch(&y_1d, num_obs, y_incumbent[0])
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))
            }
            TrustRegionState::Morbo(m) => m
                .as_mut()
                .update(&y_new.view(), y_incumbent)
                .map_err(|e| ENNError::InvalidParameter(e.to_string())),
            TrustRegionState::Global => require_one_objective(y_new.ncols()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    use ndarray::array;

    use crate::morbo_trust_region::{MorboTRSettings, Rescalarize};
    use crate::trust_region::TRLengthConfig;
    use crate::trust_region_config::TrustRegionConfig;

    #[test]
    fn a_global_region_spans_the_box_and_never_restarts() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut tr =
            TrustRegionState::from_config(2, &TrustRegionConfig::Global, &mut rng).unwrap();
        let center = array![0.2, 0.9];
        let (lower, upper) = tr.compute_bounds_1d(&center.view(), None);
        assert_eq!(lower, array![0.0, 0.0]);
        assert_eq!(upper, array![1.0, 1.0]);
        let incumbent = array![0.0];
        for num_obs in 1..50 {
            let y = array![[-(num_obs as f64)]];
            tr.tell_update_new_batch(&y.view(), &incumbent.view(), num_obs)
                .unwrap();
            assert!(!tr.needs_restart());
        }
        assert_eq!(tr.length(), 1.0);
        let wide = array![[1.0, 2.0]];
        assert!(tr
            .tell_update_new_batch(&wide.view(), &incumbent.view(), 1)
            .is_err());
    }

    #[test]
    fn trust_region_state_morbo_from_config() {
        let mut rng = StdRng::seed_from_u64(99);
        let cfg = TrustRegionConfig::Morbo(MorboTRSettings {
            num_metrics: 2,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnPropose,
        });
        let mut tr = TrustRegionState::from_config(3, &cfg, &mut rng).unwrap();
        assert!(tr.is_morbo());
        assert_eq!(tr.num_metrics(), 2);
        tr.resample_on_propose(&mut rng);
    }

    #[test]
    fn morbo_on_propose_rescalarize_changes_weights_each_propose() {
        let mut rng = StdRng::seed_from_u64(11);
        let cfg = TrustRegionConfig::Morbo(MorboTRSettings {
            num_metrics: 2,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnPropose,
        });
        let mut tr = TrustRegionState::from_config(2, &cfg, &mut rng).unwrap();
        let w0 = tr.morbo_mut().expect("morbo").weights().to_owned();
        tr.resample_on_propose(&mut rng);
        let w1 = tr.morbo_mut().expect("morbo").weights().to_owned();
        tr.resample_on_propose(&mut rng);
        let w2 = tr.morbo_mut().expect("morbo").weights().to_owned();
        assert!(!approx::relative_eq!(w0, w1, epsilon = 1e-12));
        assert!(!approx::relative_eq!(w1, w2, epsilon = 1e-12));
    }

    #[test]
    fn turbo_noise_aware_tell_update_expands_on_incumbent_not_batch_max() {
        use ndarray::Array2;

        let config = TRLengthConfig::default();
        let mut tr = TrustRegionState::Turbo(TurboTrustRegion::new(2, config));
        tr.set_num_arms(1);

        let y0 = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();
        let inc0 = array![1.0];
        tr.tell_update(&y0.view(), &inc0.view(), 1).unwrap();
        let len_before = tr.length();

        for (i, inc_val) in [2.0_f64, 3.0, 4.0].into_iter().enumerate() {
            let n = i + 2;
            let mut vals = vec![1.0];
            vals.extend(std::iter::repeat_n(0.5, n - 1));
            let y_mat = Array2::from_shape_vec((n, 1), vals).unwrap();
            let inc = array![inc_val];
            tr.tell_update(&y_mat.view(), &inc.view(), n).unwrap();
        }

        assert!(
            tr.length() > len_before,
            "trust region length should expand after three incumbent improvements \
             (incumbent 2→3→4 with flat observed batch max 1.0); \
             batch-only update treats each tell as failure"
        );
    }

    #[test]
    fn morbo_on_restart_rescalarize_unchanged_until_restart() {
        let mut rng = StdRng::seed_from_u64(12);
        let cfg = TrustRegionConfig::Morbo(MorboTRSettings {
            num_metrics: 2,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnRestart,
        });
        let mut tr = TrustRegionState::from_config(2, &cfg, &mut rng).unwrap();
        let w0 = tr.morbo_mut().expect("morbo").weights().to_owned();
        tr.resample_on_propose(&mut rng);
        let w1 = tr.morbo_mut().expect("morbo").weights().to_owned();
        assert!(approx::relative_eq!(w0, w1, epsilon = 1e-12));
        tr.restart(Some(&mut rng));
        let w2 = tr.morbo_mut().expect("morbo").weights().to_owned();
        assert!(!approx::relative_eq!(w1, w2, epsilon = 1e-12));
    }
}

#[cfg(test)]
mod rescalarize_tests {
    #[test]
    fn global_region_keeps_global_bounds_after_rescalarization() {
        let mut state = super::TrustRegionState::Global;
        state.morbo_rescalarize_incumbent(3).unwrap();
        assert!(matches!(state, super::TrustRegionState::Global));
    }
}
