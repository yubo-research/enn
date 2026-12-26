use crate::fit_samples::ScaleSearch;
use crate::fit_schedule::FitSchedule;
use crate::fitter::ENNFitter;
use crate::model::EpistemicNearestNeighbors;
use crate::params::ENNParams;
use crate::scale_trust_region::ScaleTrustRegion;

pub(crate) const BULK_APPEND_ROWS: usize = 4_096;

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct SurrogateState {
    pub(crate) params: Option<ENNParams>,
    pub(crate) fitter_params: Option<ENNParams>,
    #[serde(default)]
    pub(crate) fitter_region: Option<ScaleTrustRegion>,
    #[serde(default)]
    pub(crate) fit_schedule: FitSchedule,
    #[serde(default)]
    pub(crate) fit_seed: FitSeed,
}

pub(crate) type FitSeed = [u8; 32];

pub(crate) struct ScaleFit {
    pub(crate) search: ScaleSearch,
    pub(crate) fitter: ENNFitter,
    pub(crate) params: Option<ENNParams>,
    pub(crate) seed: FitSeed,
}

pub(crate) enum FitState {
    Unfitted,
    Frozen {
        model: EpistemicNearestNeighbors,
        params: ENNParams,
    },
    Searched {
        model: EpistemicNearestNeighbors,
        fit: Box<ScaleFit>,
    },
}

impl FitState {
    pub(crate) fn model(&self) -> Option<&EpistemicNearestNeighbors> {
        match self {
            Self::Unfitted => None,
            Self::Frozen { model, .. } | Self::Searched { model, .. } => Some(model),
        }
    }

    pub(crate) fn params(&self) -> Option<&ENNParams> {
        match self {
            Self::Unfitted => None,
            Self::Frozen { params, .. } => Some(params),
            Self::Searched { fit, .. } => fit.params.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_that_still_carry_y_moments_load_and_ignore_them() {
        let one = 1.0f64.to_bits();
        let legacy = format!("num_obs = 1\ny_sum = [{one}]\ny_sumsq = [{one}]\ny_shift = [{one}]\n");
        let state: SurrogateState = toml::from_str(&legacy).unwrap();
        assert!(state.params.is_none() && state.fitter_params.is_none());
        assert_eq!(state.fit_schedule, FitSchedule::default());
    }
}
