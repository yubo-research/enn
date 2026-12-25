use ndarray::Array1;
use rand::RngExt;

use crate::candidates_fast::generate_tr_candidates_fast;
use crate::error::ENNError;
use crate::fit_samples::ScaleSearch;
use crate::params::ENNParams;
use crate::trust_region::{TRLengthConfig, TurboTrustRegion};

pub(crate) const LOG10_SCALE_MIN: f64 = -3.0;
pub(crate) const LOG10_SCALE_MAX: f64 = 3.0;

fn to_unit(scale: f64) -> f64 {
    ((scale.log10() - LOG10_SCALE_MIN) / (LOG10_SCALE_MAX - LOG10_SCALE_MIN)).clamp(0.0, 1.0)
}

fn from_unit(u: f64) -> f64 {
    10f64.powf(LOG10_SCALE_MIN + u * (LOG10_SCALE_MAX - LOG10_SCALE_MIN))
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct ScaleTrustRegion(TurboTrustRegion);

impl ScaleTrustRegion {
    pub(crate) fn new() -> Self {
        Self(TurboTrustRegion::new(1, TRLengthConfig::default()))
    }

    pub(crate) fn propose<R: RngExt>(
        &self,
        incumbent: &ENNParams,
        search: &ScaleSearch,
        rng: &mut R,
    ) -> Result<Vec<ENNParams>, ENNError> {
        let mut center = vec![to_unit(incumbent.epistemic_variance_scale)];
        if search.infer_aleatoric_variance {
            center.push(to_unit(incumbent.aleatoric_variance_scale));
        }
        if search.infer_prior_precision {
            center.push(to_unit(incumbent.tau));
        }
        let center = Array1::from(center);
        let (lower, upper) = self.0.compute_bounds_1d(&center.view(), None);
        let units = generate_tr_candidates_fast(
            &center.view(),
            &lower,
            &upper,
            search.num_fit_candidates.get(),
            rng,
            center.len(),
        )?;
        units
            .rows()
            .into_iter()
            .map(|row| {
                let mut scales = row.iter().map(|&u| from_unit(u));
                let mut next_if = |inferred: bool| {
                    if inferred {
                        scales.next().unwrap_or(0.0)
                    } else {
                        0.0
                    }
                };
                let epistemic = next_if(true);
                let aleatoric = next_if(search.infer_aleatoric_variance);
                let tau = next_if(search.infer_prior_precision);
                ENNParams::new(incumbent.k_num_neighbors, epistemic, aleatoric)
                    .and_then(|p| p.with_tau(tau))
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))
            })
            .collect()
    }

    pub(crate) fn record_round(
        &mut self,
        incumbent_score: f64,
        best_candidate_score: f64,
        num_candidates: usize,
    ) -> Result<(), ENNError> {
        self.0.set_num_arms(num_candidates);
        self.0.set_best_value(incumbent_score);
        let num_scored = self.0.prev_num_obs() + num_candidates;
        self.0
            .update_scalar_incumbent(num_scored, best_candidate_score, 0.0)
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        if self.0.needs_restart() {
            self.0.restart();
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn length(&self) -> f64 {
        self.0.length()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_samples::test_search;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn failed_rounds(region: &mut ScaleTrustRegion, rounds: usize, candidates: usize) {
        for _ in 0..rounds {
            region.record_round(1.0, 0.0, candidates).unwrap();
        }
    }

    #[test]
    fn proposals_stay_within_half_a_side_of_the_incumbent() {
        let mut region = ScaleTrustRegion::new();
        failed_rounds(&mut region, 3, 30);
        assert_eq!(region.length(), 0.1);
        let incumbent = ENNParams::new(5, 1.0, 1e-3).unwrap();
        let mut rng = StdRng::seed_from_u64(0);
        let proposals = region
            .propose(&incumbent, &test_search(3, 300, true), &mut rng)
            .unwrap();
        assert_eq!(proposals.len(), 300);
        let widest = |scale: fn(&ENNParams) -> f64, center: f64| {
            proposals
                .iter()
                .map(|p| (scale(p) / center).log10())
                .fold((0.0f64, 0.0f64), |(lo, hi), v| (lo.min(v), hi.max(v)))
        };
        let (lo, hi) = widest(|p| p.epistemic_variance_scale, 1.0);
        assert!(lo >= -0.3 - 1e-9 && hi <= 0.3 + 1e-9 && lo < -0.25 && hi > 0.25);
        let (lo, hi) = widest(|p| p.aleatoric_variance_scale, 1e-3);
        assert!(lo >= -1e-9 && hi <= 0.3 + 1e-9 && hi > 0.25);
    }

    #[test]
    fn only_inferred_scales_are_proposed() {
        let region = ScaleTrustRegion::new();
        let incumbent = ENNParams::new(5, 1.0, 0.0).unwrap();
        for (aleatoric, tau) in [(false, false), (false, true), (true, false), (true, true)] {
            let search = ScaleSearch {
                infer_prior_precision: tau,
                ..test_search(3, 4, aleatoric)
            };
            let mut rng = StdRng::seed_from_u64(1);
            for p in region.propose(&incumbent, &search, &mut rng).unwrap() {
                assert!(p.epistemic_variance_scale != 1.0);
                assert_eq!(p.aleatoric_variance_scale > 0.0, aleatoric);
                assert_eq!(p.tau > 0.0, tau);
            }
        }
    }

    #[test]
    fn success_is_judged_within_a_round_and_not_against_earlier_rounds() {
        let mut region = ScaleTrustRegion::new();
        region.record_round(100.0, 101.0, 30).unwrap();
        for _ in 0..2 {
            region.record_round(-50.0, -49.0, 30).unwrap();
        }
        assert_eq!(region.length(), 1.6);
    }

    #[test]
    fn a_tie_is_a_failure() {
        let mut region = ScaleTrustRegion::new();
        region.record_round(2.0, 2.0, 30).unwrap();
        assert_eq!(region.length(), 0.4);
    }

    #[test]
    fn a_lone_candidate_gets_four_failures_before_the_region_shrinks() {
        let mut region = ScaleTrustRegion::new();
        failed_rounds(&mut region, 3, 1);
        assert_eq!(region.length(), 0.8);
        failed_rounds(&mut region, 1, 1);
        assert_eq!(region.length(), 0.4);
    }

    #[test]
    fn a_collapsed_region_starts_again_at_full_length() {
        let mut region = ScaleTrustRegion::new();
        failed_rounds(&mut region, 6, 30);
        assert_eq!(region.length(), 0.0125);
        failed_rounds(&mut region, 1, 30);
        assert_eq!(region.length(), 0.8);
    }

    #[test]
    fn unscorable_incumbents_and_candidates_are_tolerated() {
        let mut region = ScaleTrustRegion::new();
        region
            .record_round(f64::NEG_INFINITY, f64::NEG_INFINITY, 30)
            .unwrap();
        region.record_round(f64::NEG_INFINITY, 1.0, 30).unwrap();
        assert_eq!(region.length(), 0.8);
    }
}
