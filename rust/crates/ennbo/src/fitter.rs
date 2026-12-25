use rand::seq::index::sample;
use rand::RngExt;
use std::sync::Arc;

use crate::error::ENNError;
use crate::fit_samples::ScaleSearch;
use crate::model::EpistemicNearestNeighbors;
use crate::params::ENNParams;

pub const COUNT_TEMPERATURE_GRID: [f64; 5] = [0.1, 0.3, 1.0, 3.0, 10.0];
pub const COUNT_TAU_GRID: [f64; 6] = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0];

pub struct ENNFitter {
    pub(crate) k: i32,
    pub(crate) params: Option<ENNParams>,
}

impl ENNFitter {
    pub fn new(k: i32) -> Self {
        Self { k, params: None }
    }

    pub fn params(&self) -> Option<&ENNParams> {
        self.params.as_ref()
    }

    pub fn set_params(&mut self, params: ENNParams) {
        self.params = Some(params);
    }

    pub(crate) fn build_random_param_candidates<R: RngExt>(
        &self,
        num_random: usize,
        infer_aleatoric_variance: bool,
        infer_prior_precision: bool,
        rng: &mut R,
    ) -> Result<Vec<ENNParams>, ENNError> {
        let log_min = -3.0;
        let log_max = 3.0;
        let epi: Vec<f64> = (0..num_random)
            .map(|_| 10f64.powf(rng.random_range(log_min..=log_max)))
            .collect();
        let ale: Vec<f64> = if infer_aleatoric_variance {
            (0..num_random)
                .map(|_| 10f64.powf(rng.random_range(log_min..=log_max)))
                .collect()
        } else {
            vec![0.0; num_random]
        };
        let tau: Vec<f64> = if infer_prior_precision {
            (0..num_random)
                .map(|_| 10f64.powf(rng.random_range(log_min..=log_max)))
                .collect()
        } else {
            vec![0.0; num_random]
        };
        let paramss: Vec<ENNParams> = epi
            .iter()
            .zip(ale.iter())
            .zip(tau.iter())
            .filter_map(|((&e, &a), &t)| ENNParams::new(self.k, e, a).ok()?.with_tau(t).ok())
            .collect();
        if paramss.is_empty() {
            return ENNParams::new(self.k, 1.0, 0.0)
                .map(|p| vec![p])
                .map_err(|e| {
                    ENNError::InvalidParameter(format!("Failed to create default params: {e}"))
                });
        }
        Ok(paramss)
    }

    pub(crate) fn count_param_candidates<R: RngExt>(
        &self,
        num_random: usize,
        rng: &mut R,
    ) -> Result<Vec<ENNParams>, ENNError> {
        (0..num_random.max(1))
            .map(|_| {
                let epi = 10f64.powf(rng.random_range(-3.0..=3.0));
                let ale = COUNT_TEMPERATURE_GRID[rng.random_range(0..COUNT_TEMPERATURE_GRID.len())];
                let tau = COUNT_TAU_GRID[rng.random_range(0..COUNT_TAU_GRID.len())];
                ENNParams::new(self.k, epi, ale)
                    .and_then(|p| p.with_tau(tau))
                    .map_err(|e| ENNError::InvalidParameter(e.to_string()))
            })
            .collect()
    }

    fn commit_ask<R: RngExt>(
        &mut self,
        model: &EpistemicNearestNeighbors,
        best: ENNParams,
        num_fit_samples: usize,
        rng: &mut R,
        affine_calibrate: bool,
    ) -> Result<ENNParams, ENNError> {
        let calibrator = if affine_calibrate {
            Some(Arc::new(crate::surrogate_affine::fit_calibrator(
                model,
                &best,
                num_fit_samples,
                rng,
                crate::likelihood::Uncertainty::Total,
            )?))
        } else {
            None
        };
        let best = best.with_calibrator(calibrator);
        self.params = Some(best.clone());
        Ok(best)
    }

    pub fn ask<R: RngExt>(
        &mut self,
        model: &EpistemicNearestNeighbors,
        search: &ScaleSearch,
        params_warm_start: Option<&ENNParams>,
        rng: &mut R,
    ) -> Result<ENNParams, ENNError> {
        model.require_single_trials("ENNFitter::ask")?;
        let num_fit_samples = search.num_fit_samples.get();
        let affine_calibrate = search.affine_calibrate;
        let warm = params_warm_start.or(self.params.as_ref()).cloned();
        if model.num_obs() < 2 {
            let best = ENNParams::new(self.k, 1.0, 0.0).map_err(|e| {
                ENNError::InvalidParameter(format!("Failed to create default params: {e}"))
            })?;
            return self.commit_ask(model, best, num_fit_samples, rng, affine_calibrate);
        }
        let all_counts = model.families().iter().all(|f| !f.is_closed_form());
        let mut paramss = if all_counts {
            self.count_param_candidates(search.num_fit_candidates.get(), rng)?
        } else {
            self.build_random_param_candidates(
                search.num_fit_candidates.get(),
                search.infer_aleatoric_variance,
                search.infer_prior_precision,
                rng,
            )?
        };
        if let (true, Some(warm)) = (all_counts, warm.as_ref()) {
            paramss.push(warm.clone().with_calibrator(None));
        } else if let Some(warm) = warm {
            let warm_params = ENNParams::new(
                self.k,
                warm.epistemic_variance_scale,
                if search.infer_aleatoric_variance {
                    warm.aleatoric_variance_scale
                } else {
                    0.0
                },
            )
            .and_then(|p| {
                p.with_tau(if search.infer_prior_precision {
                    warm.tau
                } else {
                    0.0
                })
            })
            .map_err(|e| ENNError::InvalidParameter(format!("Invalid warm-start params: {e}")))?;
            paramss.push(warm_params);
        }
        let indices: Vec<usize> = {
            let n = model.len();
            let p_actual = num_fit_samples.min(n);
            if p_actual == n {
                (0..n).collect()
            } else {
                sample(rng, n, p_actual).into_iter().collect()
            }
        };

        let (train_x, train_y, _) = model.rows().train_rows_at(&indices)?;
        let logliks = crate::fit::subsample_loglik(
            model,
            &train_x.view(),
            &train_y.view(),
            &paramss,
            num_fit_samples,
            rng,
            Some(&model.y_scale().view()),
        )?;
        let best_idx = logliks
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        let best = paramss.swap_remove(best_idx);
        self.commit_ask(model, best, num_fit_samples, rng, affine_calibrate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn ask_uses_explicit_warm_start() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let train_y = array![[0.0], [1.0], [1.0], [2.0]];
        let model = crate::test_helpers::test_model(train_x, train_y, None, false);
        let warm = ENNParams::new(2, 2.5, 0.3).unwrap();
        let search = crate::fit_samples::test_search(2, 1, true);
        let ask = |seed: u64, warm: Option<&ENNParams>| {
            ENNFitter::new(2)
                .ask(&model, &search, warm, &mut StdRng::seed_from_u64(seed))
                .unwrap()
        };
        let mut warm_won = false;
        for seed in 0..20 {
            let cold = ask(seed, None);
            let p = ask(seed, Some(&warm));
            assert_eq!(p.k_num_neighbors, 2);
            assert!(
                p == cold || p == warm,
                "seed {seed}: {p:?} is neither {cold:?} nor {warm:?}"
            );
            warm_won |= p == warm;
        }
        assert!(
            warm_won,
            "the warm start never beat the single random candidate"
        );
    }

    #[test]
    fn ask_warm_start_zeros_aleatoric_when_not_inferred() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let train_y = array![[0.0], [1.0], [1.0], [2.0]];
        let model = crate::test_helpers::test_model(train_x, train_y, None, false);
        let mut fitter = ENNFitter::new(2);
        let warm = ENNParams::new(2, 2.5, 9.9).unwrap();
        let mut rng = StdRng::seed_from_u64(8);
        let p = fitter
            .ask(
                &model,
                &crate::fit_samples::test_search(2, 2, false),
                Some(&warm),
                &mut rng,
            )
            .unwrap();
        assert_eq!(p.aleatoric_variance_scale, 0.0);
    }

    #[test]
    fn affine_scale_matches_loo_residuals_against_total_se() {
        // Aleatoric-dominated params: c must make the calibrated *total* se match the
        // leave-one-out residuals, because c rescales both epistemic and aleatoric se.
        let train_x = array![[0.0], [0.1], [0.2], [0.3], [0.4], [0.5], [0.6], [0.7]];
        let train_y = array![[0.3], [-0.2], [0.5], [0.1], [0.9], [0.2], [1.1], [0.6]];
        let model = crate::test_helpers::test_model(train_x.clone(), train_y.clone(), None, false);
        let n = model.len();
        let best = ENNParams::new(2, 0.01, 3.0).unwrap();
        let p = ENNFitter::new(2)
            .commit_ask(&model, best, n, &mut StdRng::seed_from_u64(0), true)
            .unwrap();
        let flags = crate::params::PosteriorFlags::new().with_exclude_nearest(true);
        let post = model.posterior(&train_x.view(), &p, &flags).unwrap();
        let rms = |v: Vec<f64>| (v.iter().map(|e| e * e).sum::<f64>() / v.len() as f64).sqrt();
        let resid: Vec<f64> = post
            .latent_mean()
            .iter()
            .zip(train_y.iter())
            .map(|(m, y)| y - m)
            .collect();
        let se_total = post.latent_se(crate::likelihood::Uncertainty::Total);
        let (r, s) = (rms(resid), rms(se_total.iter().copied().collect()));
        assert!((r - s).abs() < 1e-9 * r.max(1.0), "rms resid {r} != rms total se {s}");
    }

    #[test]
    fn ask_returns_defaults_when_num_obs_lt_2() {
        let train_x = array![[0.0, 0.0]];
        let train_y = array![[0.0]];
        let model = crate::test_helpers::test_model(train_x, train_y, None, false);
        let mut fitter = ENNFitter::new(3);
        let mut rng = StdRng::seed_from_u64(1);
        let p = fitter
            .ask(
                &model,
                &crate::fit_samples::test_search(3, 5, true),
                None,
                &mut rng,
            )
            .unwrap();
        assert_eq!(p.k_num_neighbors, 3);
        assert!((p.epistemic_variance_scale - 1.0).abs() < 1e-12);
        assert!((p.aleatoric_variance_scale - 0.0).abs() < 1e-12);
    }

    #[test]
    fn kiss_fitter_random_params() {
        let fitter = ENNFitter::new(2);
        let mut rng = StdRng::seed_from_u64(0);
        let cands = fitter
            .build_random_param_candidates(3, true, false, &mut rng)
            .unwrap();
        assert_eq!(cands.len(), 3);
        assert!(cands.iter().all(|p| p.tau == 0.0));
    }

    #[test]
    fn candidates_keep_scales_and_zero_tau_unless_prior_is_inferred() {
        let fitter = ENNFitter::new(2);
        let mut off_rng = StdRng::seed_from_u64(5);
        let mut on_rng = StdRng::seed_from_u64(5);
        let off = fitter
            .build_random_param_candidates(20, true, false, &mut off_rng)
            .unwrap();
        let on = fitter
            .build_random_param_candidates(20, true, true, &mut on_rng)
            .unwrap();
        assert!(off.iter().all(|p| p.tau == 0.0));
        assert!(on.iter().all(|p| (1e-3..=1e3).contains(&p.tau)));
        for (p, q) in off.iter().zip(&on) {
            assert_eq!(p.epistemic_variance_scale, q.epistemic_variance_scale);
            assert_eq!(p.aleatoric_variance_scale, q.aleatoric_variance_scale);
        }
    }

    #[test]
    fn ask_keeps_warm_tau_only_when_prior_is_inferred() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
        let train_y = array![[0.1], [-0.2], [0.3], [-0.1], [0.0]];
        let model = crate::test_helpers::test_model(train_x, train_y, None, false);
        let warm = ENNParams::new(2, 2.5, 0.1).unwrap().with_tau(4.0).unwrap();
        let mut carried = false;
        for seed in 0..30 {
            let mut fitter = ENNFitter::new(2);
            let mut rng = StdRng::seed_from_u64(seed);
            let off = fitter
                .ask(
                    &model,
                    &crate::fit_samples::test_search(4, 6, false),
                    Some(&warm),
                    &mut rng,
                )
                .unwrap();
            assert_eq!(off.tau, 0.0);
            let mut search = crate::fit_samples::test_search(4, 6, false);
            search.infer_prior_precision = true;
            let on = ENNFitter::new(2)
                .ask(
                    &model,
                    &search,
                    Some(&warm),
                    &mut StdRng::seed_from_u64(seed),
                )
                .unwrap();
            assert!(on.tau.is_finite() && on.tau >= 0.0);
            carried |= on.tau == 4.0;
        }
        assert!(carried, "warm-start tau was never selected");
    }

    #[test]
    fn count_models_search_temperature_and_prior_grids() {
        let fitter = ENNFitter::new(4);
        let cands = fitter.count_param_candidates(30, &mut StdRng::seed_from_u64(2)).unwrap();
        assert_eq!(cands.len(), 30);
        for p in &cands {
            assert!(COUNT_TEMPERATURE_GRID.contains(&p.aleatoric_variance_scale));
            assert!(COUNT_TAU_GRID.contains(&p.tau));
            assert!((1e-3..=1e3).contains(&p.epistemic_variance_scale));
        }
        let x = ndarray::Array2::from_shape_fn((40, 1), |(i, _)| i as f64 / 40.0);
        let y = x.mapv(|v| (4.0 * v).floor());
        let fams = Some(vec![crate::likelihood::Likelihood::Poisson]);
        let model = crate::test_helpers::test_model_with(false, |layout| {
            EpistemicNearestNeighbors::new_with_storage(x, y, None, layout, fams).unwrap()
        });
        let search = crate::fit_samples::test_search(20, 8, false);
        let p = ENNFitter::new(4)
            .ask(&model, &search, None, &mut StdRng::seed_from_u64(3))
            .unwrap();
        assert!(COUNT_TEMPERATURE_GRID.contains(&p.aleatoric_variance_scale));
        assert!(COUNT_TAU_GRID.contains(&p.tau));
    }
}
