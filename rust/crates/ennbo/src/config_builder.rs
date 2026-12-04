use crate::config::{
    turbo_enn_config, AcquisitionConfig, CandidateConfig, OptimizerConfig, OptimizerInitKind,
    SurrogateConfig,
};
use crate::error::ENNError;
use crate::layout::EnnLayout;
use crate::surrogate::ENNSurrogateConfig;
use crate::trust_region_config::TrustRegionConfig;

pub struct TurboEnnBuilder {
    config: OptimizerConfig,
    kind: OptimizerInitKind,
    num_init: Option<usize>,
}

impl TurboEnnBuilder {
    pub fn acquisition(mut self, acquisition: AcquisitionConfig) -> Self {
        self.config.acquisition = acquisition;
        self
    }

    pub fn candidates(mut self, candidates: CandidateConfig) -> Self {
        self.config.candidates = candidates;
        self
    }

    pub fn trust_region(mut self, trust_region: crate::TrustRegionConfig) -> Self {
        self.config.trust_region = trust_region;
        self
    }

    pub fn surrogate(mut self, surrogate: ENNSurrogateConfig) -> Self {
        self.config.surrogate = SurrogateConfig::ENN(surrogate);
        self
    }

    pub fn lhd_only(mut self) -> Self {
        self.kind = OptimizerInitKind::LhdOnly;
        self.config.surrogate = SurrogateConfig::None;
        self.config.trust_region = TrustRegionConfig::Global;
        self.config.acquisition = AcquisitionConfig::Random;
        self
    }

    pub fn num_init(mut self, num_init: Option<usize>) -> Self {
        self.num_init = num_init;
        self
    }

    pub fn build(self) -> Result<(OptimizerConfig, Option<usize>), ENNError> {
        self.config.validate_kind(self.kind)?;
        Ok((self.config, self.num_init))
    }
}

impl OptimizerConfig {
    pub fn turbo_enn(layout: EnnLayout) -> TurboEnnBuilder {
        TurboEnnBuilder {
            config: turbo_enn_config(layout),
            kind: OptimizerInitKind::Hybrid,
            num_init: None,
        }
    }
}
