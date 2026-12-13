#![allow(clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(missing_docs)]

#[allow(missing_docs)]
mod ennbo_build_api;
pub mod ennbo_build {
    use super::ennbo_build_api::define_ennbo_build_api;
    use super::link_search;
    define_ennbo_build_api!(link_search);
}
#[allow(missing_docs)]
pub mod acquisition;
pub mod acquisition_config;
#[allow(missing_docs)]
pub mod backend;
#[allow(missing_docs)]
pub mod benchmarks;
#[allow(missing_docs)]
pub mod calibration;
pub mod calibration_counts;
pub mod calibration_shapes;
#[allow(missing_docs)]
pub mod candidates;
#[allow(missing_docs)]
pub mod candidates_fast;
#[allow(missing_docs)]
pub mod config;
pub mod config_builder;
#[allow(missing_docs)]
pub mod disk_bpann;
pub mod distribution;
#[allow(missing_docs)]
pub mod draw;
#[allow(missing_docs)]
pub mod enn_overrides;
#[allow(missing_docs)]
pub mod error;
mod exact;
#[allow(missing_docs)]
pub mod file_config;
#[allow(missing_docs)]
pub mod fit;
#[allow(missing_docs)]
pub mod fit_samples;
#[allow(missing_docs)]
pub mod fitter;
#[cfg(test)]
mod golden_parity;
#[allow(missing_docs)]
pub mod hash;
#[allow(missing_docs)]
pub mod hypervolume;
#[allow(missing_docs)]
pub mod incumbent_tracker;
#[allow(missing_docs)]
pub mod layout;

#[allow(missing_docs)]
pub mod link_search;
pub mod likelihood;
#[allow(missing_docs)]
pub mod metric_auto;
pub mod metric_candidates;
#[allow(missing_docs)]
pub mod metric_loo;
pub mod metric_probe;
#[allow(missing_docs)]
pub mod metric_sobol;
#[allow(missing_docs)]
pub mod metric_weights;
#[allow(missing_docs)]
pub mod model;
#[allow(missing_docs)]
pub mod morbo_override;
#[allow(missing_docs)]
pub mod morbo_trust_region;
#[allow(missing_docs)]
pub mod ndtri;
#[allow(missing_docs)]
pub mod neighbor_count;
#[allow(missing_docs)]
pub mod normal_cdf;
#[allow(missing_docs)]
pub mod numpy_pcg;
#[allow(missing_docs)]
pub mod numpy_seed;
#[allow(missing_docs)]
pub mod numpy_ziggurat_tables;
#[allow(missing_docs)]
pub mod optimizer;
#[allow(missing_docs)]
pub mod optimizer_factory;
#[allow(missing_docs)]
pub mod params;
#[allow(missing_docs)]
pub mod philox;
#[allow(missing_docs)]
pub mod philox_hash;
#[allow(missing_docs)]
pub mod posterior;
#[allow(missing_docs)]
pub mod reservoir;
#[allow(missing_docs)]
pub mod stats;

pub(crate) mod store_identity;
#[allow(missing_docs)]
pub mod strategy;
pub mod strategy_state;
#[allow(missing_docs)]
pub mod surrogate;
#[allow(missing_docs)]
pub mod surrogate_affine;
mod surrogate_config;
pub(crate) mod surrogate_state;
mod surrogate_traits;
#[allow(missing_docs)]
pub mod traits;
#[allow(missing_docs)]
pub mod trust_region;
#[allow(missing_docs)]
pub mod trust_region_config;
#[allow(missing_docs)]
pub mod util;

#[cfg(test)]
pub(crate) mod test_helpers;

pub use acquisition::AcquisitionError;
pub use acquisition::ParetoAcquisition;
pub use acquisition::RandomAcquisition;
pub use acquisition::ThompsonAcquisition;
pub use acquisition::UCBAcquisition;
pub use backend::DiskBpannEnnBackend;
pub use backend::EnnBackend;
pub use benchmarks::Ackley;
pub use benchmarks::DoubleAckley;
pub use calibration::AffineCalibrator;
pub use candidates::from_unit;
pub use candidates::generate_candidates;
pub use candidates::generate_lhd;
pub use candidates::sobol_sequence;
pub use candidates::to_unit;
pub use candidates::CandidateRV;
pub use config::lhd_only_config;
pub use config::require_fit_samples;
pub use config::turbo_enn_config;
pub use config::turbo_zero_config;
pub use config::validate_optimizer_rules;
pub use config::AcquisitionConfig;
pub use config::CandidateConfig;
pub use config::ConfigOverrides;
pub use config::InitStrategy;
pub use config::OptimizerConfig;
pub use config::OptimizerInitKind;
pub use config::OptimizerRuleSet;
pub use config::SurrogateConfig;
pub use config::DEFAULT_UCB_BETA;
pub use config_builder::TurboEnnBuilder;
pub use draw::Candidates;
pub use draw::ConditionalPosteriorDrawInternals;
pub use draw::DrawInternals;
pub use draw::NeighborData;
pub use enn_overrides::EnnOverrides;
pub use error::ENNError;
pub use error::EPS_VAR;
pub use file_config::default_config_path;
pub use file_config::ensure_config_file;
pub use file_config::install_bpann_tuning_from_config;
pub use file_config::set_config_path;
pub use file_config::BpannConfig;
pub use file_config::Config;
pub use file_config::ConfigFile;
pub use fit::subsample_loglik;
pub use fit::subsample_loglik_model;
pub use fit_samples::FitSamples;
pub use fit_samples::ScaleSearch;
pub use fitter::ENNFitter;
pub use hash::normal_hash_batch_multi_seed_fast;
pub use hypervolume::hypervolume_2d_max;
pub use incumbent_tracker::IncrementalIncumbentTracker;
pub use layout::EnnLayout;
pub use model::EnnIndexAccess;
pub use model::EnnRowAccess;
pub use model::EpistemicNearestNeighbors;
pub use morbo_trust_region::MorboTRSettings;
pub use morbo_trust_region::MorboTrustRegion;
pub use morbo_trust_region::Rescalarize;
pub use neighbor_count::NeighborCount;
pub use optimizer::obs_access::ObsAccess;
pub use optimizer::run_store::{create_run, RunKind, RunRecipe};
pub use optimizer::ObservationDelta;
pub use optimizer::Optimizer;
pub use optimizer::Telemetry;
pub use optimizer_factory::create_optimizer_enn;
pub use optimizer_factory::create_optimizer_enn_with_overrides;
pub use optimizer_factory::create_optimizer_lhd;
pub use optimizer_factory::create_optimizer_zero;
pub use distribution::ENNDistribution;
pub use distribution::ENNNormal;
pub use likelihood::Likelihood;
pub use likelihood::Uncertainty;
pub use params::ENNParams;
pub use params::ParamsError;
pub use params::PosteriorFlags;
pub use philox_hash::normal_hash_batch_multi_seed;
pub use posterior::compute_conditional_posterior_internals;
pub use posterior::compute_posterior_internals;
pub use posterior::idx_nested_to_array2;
pub use posterior::WeightedPosteriorData;
pub use stats::WeightedStats;
pub use strategy::Strategy;
pub use surrogate::ENNSurrogate;
pub use surrogate::ENNSurrogateConfig;
pub use surrogate::Surrogate;
pub use traits::PosteriorComputation;
pub use trust_region::NoTrustRegion;
pub use trust_region::TRLengthConfig;
pub use trust_region::TrustRegionError;
pub use trust_region::TurboTrustRegion;
pub use trust_region_config::TrustRegionConfig;
pub use trust_region_config::TrustRegionKind;
pub use util::argmax_random_tie;
pub use util::calculate_sobol_indices;
pub use util::pareto_front_2d_maximize;
pub use util::standardize_y;

pub fn leaf_coefficient() -> f64 {
    ennbo_bpann::index::tree_search::leaf_coefficient()
}

pub fn set_leaf_coefficient(value: f64) {
    ennbo_bpann::index::tree_search::set_leaf_coefficient(value);
}

pub fn exact_fallback() -> bool {
    ennbo_bpann::index::tree_search::exact_fallback()
}

pub fn set_exact_fallback(value: bool) {
    ennbo_bpann::index::tree_search::set_exact_fallback(value);
}

pub use ennbo_bpann::index::tree_search::WalkTotals;

pub fn take_walk_totals() -> WalkTotals {
    ennbo_bpann::index::tree_search::take_walk_totals()
}

pub mod categorical;

pub mod categorical_encoder;
pub mod categorical_plan;

mod input_history_disk;

mod categorical_values;

pub mod online_output_weights;
