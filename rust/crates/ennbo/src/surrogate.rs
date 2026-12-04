use ndarray::{Array1, Array2, Array3, ArrayView2};
use rand::Rng;
use rand::SeedableRng;

pub use crate::surrogate_config::ENNSurrogateConfig;
pub use crate::surrogate_traits::{BoxedSurrogate, Surrogate};

use crate::distribution::ENNDistribution;
use crate::error::ENNError;
use crate::likelihood::Likelihood;
use crate::fit_samples::FitSamples;
use crate::fitter::ENNFitter;
use crate::model::EpistemicNearestNeighbors;
use crate::params::{ENNParams, PosteriorFlags};
use crate::surrogate_state::{AppendInput, AppendPlan, FitState, ScaleFit, SurrogateState};

fn next_function_seeds(rng: &mut dyn Rng, num_samples: usize) -> Vec<i64> {
    let mut seed_bytes = [0u8; 8];
    rng.fill_bytes(&mut seed_bytes);
    let base_seed = u64::from_le_bytes(seed_bytes) as i64;
    (0..num_samples as i64).map(|i| base_seed + i).collect()
}

pub struct ENNSurrogate {
    config: ENNSurrogateConfig,
    state: FitState,
    replaying: bool,
}

impl ENNSurrogate {
    pub fn new(config: ENNSurrogateConfig) -> Self {
        Self {
            config,
            state: FitState::Unfitted,
            replaying: false,
        }
    }

    pub fn model(&self) -> Option<&EpistemicNearestNeighbors> {
        self.state.model()
    }

    pub fn params(&self) -> Option<&ENNParams> {
        self.state.params()
    }

    fn fitted_model(&self) -> Result<&EpistemicNearestNeighbors, ENNError> {
        self.state
            .model()
            .ok_or_else(|| ENNError::InvalidParameter("Surrogate not fitted".to_string()))
    }

    fn params_or_default(&self) -> Result<ENNParams, ENNError> {
        match self.state.params() {
            Some(p) => Ok(p.clone()),
            None => self.config.default_params(),
        }
    }

    fn construct_model(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<EpistemicNearestNeighbors, ENNError> {
        EpistemicNearestNeighbors::new_configured(
            x.to_owned(),
            y.to_owned(),
            yvar.map(|v| v.to_owned()),
            self.config.layout.clone(),
            self.config.families.clone(),
            self.config.tied_dims.clone(),
        )
    }

    fn search_scales(&mut self, rng: &mut rand::rngs::StdRng) -> Result<(), ENNError> {
        if let FitState::Searched { model, fit } = &mut self.state {
            let ScaleFit {
                search,
                fitter,
                params,
            } = fit.as_mut();
            *params = Some(fitter.ask(model, search, params.as_ref(), rng)?);
        }
        Ok(())
    }

    fn apply_plan(
        &mut self,
        plan: AppendPlan,
        rng: &mut rand::rngs::StdRng,
    ) -> Result<(), ENNError> {
        if plan.sync {
            self.fitted_model()?.ensure_index_sync()?;
        }
        if plan.search {
            self.search_scales(rng)?;
        }
        if plan.release {
            self.fitted_model()?
                .index_access()
                .release_observation_pages()?;
        }
        Ok(())
    }

    fn fit_append_internal(
        &mut self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        rng: &mut rand::rngs::StdRng,
    ) -> Result<(), ENNError> {
        match &mut self.state {
            FitState::Unfitted => return self.start_model(x_new, y_new, yvar_new, None, rng),
            FitState::Frozen { model, .. } | FitState::Searched { model, .. } => {
                if !self.replaying {
                    model.add(x_new, y_new, yvar_new)?;
                }
            }
        }
        let has_params = self.state.params().is_some();
        let frozen = matches!(self.state, FitState::Frozen { .. });
        self.apply_plan(
            AppendPlan::new(AppendInput {
                rows: x_new.nrows(),
                frozen,
                has_params,
                initial: false,
            }),
            rng,
        )
    }

    fn start_model(
        &mut self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        warm: Option<ENNParams>,
        rng: &mut rand::rngs::StdRng,
    ) -> Result<(), ENNError> {
        let model = self.construct_model(x_new, y_new, yvar_new)?;
        self.state = match self.config.fit_samples {
            FitSamples::Frozen => FitState::Frozen {
                model,
                params: self.config.default_params()?,
            },
            FitSamples::Draw(search) => FitState::Searched {
                model,
                fit: Box::new(ScaleFit {
                    search,
                    fitter: ENNFitter::new(self.config.k.get()),
                    params: warm,
                }),
            },
        };
        let frozen = self.config.fit_samples.is_frozen();
        self.apply_plan(
            AppendPlan::new(AppendInput {
                rows: x_new.nrows(),
                frozen,
                has_params: false,
                initial: true,
            }),
            rng,
        )
    }
}

impl Surrogate for ENNSurrogate {
    fn fitted_num_metrics(&self) -> Option<usize> {
        self.state.model().map(|m| m.num_metrics())
    }

    fn observation_count(&self) -> Option<usize> {
        self.state.model().map(|m| m.len())
    }

    fn observation_row_x(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        self.fitted_model()?.rows().row_x(idx)
    }

    fn observation_row_y(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        self.fitted_model()?.rows().row_y(idx)
    }

    fn observations_y(&self) -> Result<Option<Array2<f64>>, ENNError> {
        let model = match self.state.model() {
            Some(m) => m,
            None => return Ok(None),
        };
        let n = model.len();
        if n == 0 {
            return Ok(None);
        }
        let mut y = Array2::zeros((n, model.num_metrics()));
        for i in 0..n {
            y.row_mut(i).assign(&model.rows().row_y(i)?);
        }
        Ok(Some(y))
    }

    fn observations_x(&self) -> Result<Option<Array2<f64>>, ENNError> {
        let Some(model) = self.state.model() else {
            return Ok(None);
        };
        if model.is_empty() {
            return Ok(None);
        }
        let indices: Vec<_> = (0..model.len()).collect();
        Ok(Some(model.rows().train_rows_at(&indices)?.0))
    }

    fn fit(
        &mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: &mut dyn Rng,
    ) -> Result<(), ENNError> {
        let mut seed_bytes = [0u8; 32];
        rng.fill_bytes(&mut seed_bytes);
        let mut local_rng = rand::rngs::StdRng::from_seed(seed_bytes);
        let warm = self
            .state
            .params()
            .cloned()
            .map(|p| p.with_calibrator(None));
        self.clear_observations()?;
        self.start_model(x, y, yvar, warm, &mut local_rng)
    }

    fn fit_append(
        &mut self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
        rng: &mut dyn Rng,
    ) -> Result<(), ENNError> {
        let mut seed_bytes = [0u8; 32];
        rng.fill_bytes(&mut seed_bytes);
        let mut local_rng = rand::rngs::StdRng::from_seed(seed_bytes);
        self.fit_append_internal(x_new, y_new, yvar_new, &mut local_rng)
    }

    fn validate_append(
        &self,
        x_new: &ArrayView2<f64>,
        y_new: &ArrayView2<f64>,
        yvar_new: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        let Some(model) = self.state.model() else {
            return EpistemicNearestNeighbors::validate_first_rows(
                x_new,
                y_new,
                yvar_new,
                self.config.families.as_deref(),
            );
        };
        model.prepare_new_rows(x_new, y_new, yvar_new).map(|_| ())
    }

    fn schedule_background_flush(&self) -> Result<(), ENNError> {
        if let Some(model) = self.state.model() {
            model.backend.schedule_background_flush()
        } else {
            Ok(())
        }
    }

    fn wait_for_background_flush(&self) -> Result<(), ENNError> {
        if let Some(model) = self.state.model() {
            model.backend.wait_for_flush()
        } else {
            Ok(())
        }
    }

    fn release_observation_pages(&self) -> Result<(), ENNError> {
        if let Some(model) = self.state.model() {
            model.index_access().release_observation_pages()
        } else {
            Ok(())
        }
    }

    fn clear_observations(&mut self) -> Result<(), ENNError> {
        let had_model = match self.state.model() {
            Some(model) => {
                model.backend.wait_for_flush()?;
                true
            }
            None => false,
        };
        self.state = FitState::Unfitted;
        if had_model {
            crate::store_identity::remove_store(self.config.layout.work_dir())?;
        }
        Ok(())
    }

    fn predict(&self, x: &ArrayView2<f64>) -> Result<ENNDistribution, ENNError> {
        let model = self.fitted_model()?;
        let params = self.params_or_default()?;
        model.posterior(x, &params, &PosteriorFlags::new())
    }

    fn families(&self) -> Vec<Likelihood> {
        match (self.state.model(), &self.config.families) {
            (Some(model), _) => model.families().to_vec(),
            (None, Some(families)) => families.clone(),
            (None, None) => Vec::new(),
        }
    }

    fn sample(
        &self,
        x: &ArrayView2<f64>,
        num_samples: usize,
        rng: &mut dyn Rng,
    ) -> Result<Array3<f64>, ENNError> {
        let model = self.fitted_model()?;
        let params = self.params_or_default()?;

        let flags = PosteriorFlags::new();
        let function_seeds = next_function_seeds(rng, num_samples);
        let (draws, _) =
            model.posterior_function_draw_latent(x, &params, &function_seeds, &flags)?;
        Ok(draws)
    }

    fn durable_state(&self) -> Result<Option<SurrogateState>, ENNError> {
        if self.state.model().is_none() {
            return Ok(None);
        }
        let fitter_params = match &self.state {
            FitState::Searched { fit, .. } => fit.fitter.params().cloned(),
            FitState::Frozen { .. } | FitState::Unfitted => None,
        };
        Ok(Some(SurrogateState {
            params: self.state.params().cloned(),
            fitter_params,
        }))
    }

    fn restore_state(&mut self, saved: Option<SurrogateState>) -> Result<(), ENNError> {
        let work_dir = self.config.layout.work_dir();
        if !crate::store_identity::holds_committed_store(work_dir)? {
            return Ok(());
        }
        let model = EpistemicNearestNeighbors::open(work_dir)?;
        let wanted = crate::likelihood::resolve_families(
            self.config.families.clone(),
            model.num_metrics(),
        )?;
        if model.families() != wanted.as_slice() {
            return Err(ENNError::InvalidParameter(format!(
                "the store at {} was written with likelihood families {:?}, but the surrogate is \
                 configured with {:?}",
                work_dir.display(),
                model.families(),
                wanted
            )));
        }
        let (params, fitter_params) = match saved {
            Some(saved) => (saved.params, saved.fitter_params),
            None => (None, None),
        };
        self.state = match self.config.fit_samples {
            FitSamples::Frozen => FitState::Frozen {
                params: match params {
                    Some(params) => params,
                    None => self.config.default_params()?,
                },
                model,
            },
            FitSamples::Draw(search) => {
                let mut fitter = ENNFitter::new(self.config.k.get());
                if let Some(saved) = fitter_params {
                    fitter.set_params(saved);
                }
                FitState::Searched {
                    model,
                    fit: Box::new(ScaleFit {
                        search,
                        fitter,
                        params,
                    }),
                }
            }
        };
        Ok(())
    }

    fn flush_rows(&self) -> Result<(), ENNError> {
        match self.state.model() {
            Some(model) => {
                model.backend.wait_for_flush()?;
                model.persist_index_to_disk()
            }
            None => Ok(()),
        }
    }

    fn set_replaying(&mut self, replaying: bool) {
        self.replaying = replaying;
    }

    fn lengthscales(&self) -> Option<Array1<f64>> {
        if !self.config.layout.weighting() {
            return None;
        }
        let weights = self.state.model()?.metric_weights()?;
        Some(Array1::from(crate::metric_weights::trust_region_sides(
            weights,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::EnnLayout;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn test_enn_surrogate_fit_predict() {
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(3, 5).unwrap(),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let mut surrogate = ENNSurrogate::new(config);

        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [1.0], [2.0]];

        let mut rng = StdRng::seed_from_u64(42);
        surrogate.fit(&x.view(), &y.view(), None, &mut rng).unwrap();

        assert!(surrogate.model().is_some());
        assert!(surrogate.params().is_some());

        let x_query = array![[0.5, 0.5]];
        let pred = surrogate.predict(&x_query.view()).unwrap();
        assert_eq!(pred.latent_mean().shape(), &[1, 1]);
        assert!(pred.latent_mean()[[0, 0]].is_finite());
    }

    #[test]
    fn freeze_params_keeps_unit_epistemic_and_zero_aleatoric() {
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: FitSamples::Frozen,
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let mut surrogate = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(1);
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
        let y = array![[0.0], [1.0], [1.0], [2.0], [0.4]];
        surrogate
            .fit_append(&x.view(), &y.view(), None, &mut rng)
            .unwrap();
        let params = surrogate.params().unwrap();
        assert_eq!(params.k_num_neighbors, 2);
        assert_eq!(params.epistemic_variance_scale, 1.0);
        assert_eq!(params.aleatoric_variance_scale, 0.0);
        surrogate
            .fit_append(
                &array![[0.2, 0.2]].view(),
                &array![[0.3]].view(),
                None,
                &mut rng,
            )
            .unwrap();
        let params = surrogate.params().unwrap();
        assert_eq!(params.epistemic_variance_scale, 1.0);
        assert_eq!(params.aleatoric_variance_scale, 0.0);
    }

    #[test]
    fn affine_flag_off_matches_itself_and_on_changes_prediction() {
        let x = array![[0.0], [0.25], [0.5], [0.75], [1.0], [1.25]];
        let y = array![[1.0], [1.5], [2.0], [2.5], [3.0], [3.5]];
        let query = array![[0.6]];
        let dir = tempfile::tempdir().unwrap();
        let base = ENNSurrogateConfig {
            k: crate::NeighborCount::new(3).unwrap(),
            fit_samples: FitSamples::Draw(crate::fit_samples::test_search(6, 4, false)),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let in_subdir = |name: &str| ENNSurrogateConfig {
            layout: crate::layout::EnnLayout::new(dir.path().join(name), false).unwrap(),
            ..base.clone()
        };
        let mut off_a = ENNSurrogate::new(in_subdir("off_a"));
        let mut off_b = ENNSurrogate::new(in_subdir("off_b"));
        let mut on_cfg = in_subdir("on");
        if let FitSamples::Draw(search) = &mut on_cfg.fit_samples {
            search.affine_calibrate = true;
        }
        let mut on = ENNSurrogate::new(on_cfg);
        off_a
            .fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(1))
            .unwrap();
        off_b
            .fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(1))
            .unwrap();
        on.fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(1))
            .unwrap();
        let a = off_a.predict(&query.view()).unwrap();
        let b = off_b.predict(&query.view()).unwrap();
        let c = on.predict(&query.view()).unwrap();
        assert_eq!(a.latent_mean()[[0, 0]], b.latent_mean()[[0, 0]]);
        assert_eq!(a.latent_se(crate::likelihood::Uncertainty::Total)[[0, 0]], b.latent_se(crate::likelihood::Uncertainty::Total)[[0, 0]]);
        assert!(off_a.params().unwrap().calibrator.is_none());
        let on_params = on.params().unwrap();
        let cal = on_params
            .calibrator
            .as_ref()
            .expect("flag on stores a calibrator");
        let mu_gap = (c.latent_mean()[[0, 0]] - a.latent_mean()[[0, 0]]).abs();
        let se_gap = (c.latent_se(crate::likelihood::Uncertainty::Total)[[0, 0]] - a.latent_se(crate::likelihood::Uncertainty::Total)[[0, 0]]).abs();
        let moved = mu_gap > 1e-8 || se_gap > 1e-8;
        assert!(moved, "cal a={} b={} c={}", cal.a[0], cal.b[0], cal.c[0]);
    }

    #[test]
    fn regression_incremental_fit_refreshes_prefix_yvar_to_match_full_refit() {
        let dir = tempfile::tempdir().unwrap();
        let config = |name: &str| ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(2, 4).unwrap(),
            ..ENNSurrogateConfig::new(
                crate::layout::EnnLayout::new(dir.path().join(name), false).unwrap(),
            )
        };
        let x0 = array![[0.0, 0.0], [1.0, 0.0]];
        let y0 = array![[0.0], [1.0]];
        let yvar0 = array![[1.0], [2.0]];
        let x1 = array![[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]];
        let y1 = array![[0.0], [1.0], [5.0]];
        let yvar1 = array![[1.0e6], [2.0], [1.0]];

        let mut rng_a = StdRng::seed_from_u64(11);
        let mut sur_inc = ENNSurrogate::new(config("incremental"));
        sur_inc
            .fit(&x0.view(), &y0.view(), Some(&yvar0.view()), &mut rng_a)
            .unwrap();
        sur_inc
            .fit(&x1.view(), &y1.view(), Some(&yvar1.view()), &mut rng_a)
            .unwrap();
        let v_inc = sur_inc
            .model()
            .unwrap()
            .rows()
            .row_yvar(0)
            .unwrap()
            .unwrap()[[0]];

        let mut rng_b = StdRng::seed_from_u64(11);
        let mut sur_full = ENNSurrogate::new(config("full"));
        sur_full
            .fit(&x1.view(), &y1.view(), Some(&yvar1.view()), &mut rng_b)
            .unwrap();
        let v_full = sur_full
            .model()
            .unwrap()
            .rows()
            .row_yvar(0)
            .unwrap()
            .unwrap()[[0]];

        assert!(
            (v_inc - v_full).abs() < 1e-9,
            "train_yvar row0 incremental={v_inc} full_refit={v_full} (prefix yvar must refresh)"
        );
    }

    #[test]
    fn regression_incremental_fit_rejects_nan_y_on_append() {
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(2, 4).unwrap(),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let x0 = array![[0.0, 0.0], [1.0, 0.0]];
        let y0 = array![[0.0], [1.0]];
        let x1 = array![[0.0, 0.0], [1.0, 0.0], [0.5, 0.5]];
        let y1 = array![[0.0], [1.0], [f64::NAN]];

        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(42);
        sur.fit(&x0.view(), &y0.view(), None, &mut rng).unwrap();
        let result = sur.fit(&x1.view(), &y1.view(), None, &mut rng);
        assert!(
            result.is_err(),
            "non-finite y on incremental append must be rejected (use tell)"
        );
    }

    #[test]
    fn kiss_surrogate_config_default() {
        let dir = tempfile::tempdir().unwrap();
        let cfg =
            ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
        assert!(cfg.k.get() >= 1);
    }

    #[test]
    fn calibrated_samples_are_latent_draws_and_use_one_seed() {
        let x = array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [2.0, 2.0],
            [1.0, 1.0],
            [2.0, 0.0]
        ];
        let y = array![[0.1], [0.2], [0.8], [0.9], [0.5], [0.3]];
        let query = array![[0.5, 0.5], [1.5, 1.0]];
        let dir = tempfile::tempdir().unwrap();
        let mut search = crate::fit_samples::test_search(6, 4, false);
        search.affine_calibrate = true;
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(3).unwrap(),
            fit_samples: FitSamples::Draw(search),
            families: Some(vec![crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap()]),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let mut sur = ENNSurrogate::new(config);
        sur.fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(7))
            .unwrap();
        let model = sur.model().unwrap();
        let params = sur.params().unwrap();
        assert!(params.calibrator.is_some());

        let mut rng = StdRng::seed_from_u64(5);
        let mut expected_rng = StdRng::seed_from_u64(5);
        let seeds = next_function_seeds(&mut expected_rng, 2);
        let latent = sur.sample(&query.view(), 2, &mut rng).unwrap();
        assert_eq!(rng.next_u64(), expected_rng.next_u64());

        let (published, _) = model
            .posterior_function_draw(&query.view(), params, &seeds, &PosteriorFlags::new())
            .unwrap();
        let published = published.permuted_axes([2, 0, 1]);
        for (got, want) in latent.iter().zip(published.iter()) {
            let clipped = got.clamp(0.0, 1.0);
            assert!((clipped - want).abs() < 1e-9, "got {got} want {want}");
        }
    }

    #[test]
    fn surrogate_model_scales_natural_y_under_y_bounds() {
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]];
        let y = array![[0.0], [0.2], [0.8], [1.0]];
        let bounds = vec![crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap()];
        let z_std = y.std_axis(ndarray::Axis(0), 0.0)[0];

        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(4, 4).unwrap(),
            families: Some(bounds),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(7);
        sur.fit(&x.view(), &y.view(), None, &mut rng).unwrap();
        let scale = sur.model().unwrap().y_scale()[0];
        assert!(
            (scale - z_std).abs() < 1e-9,
            "the scale search must see natural y: got {scale} want {z_std}"
        );
    }

    #[test]
    fn fit_append_disk_drains_pending_before_search() {
        use ndarray::Array2;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(2, 2).unwrap(),
            ..ENNSurrogateConfig::new(
                crate::layout::EnnLayout::new(dir.path().to_path_buf(), false).unwrap(),
            )
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(7);
        let x0 = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y0 = array![[0.0], [1.0], [0.5]];
        sur.fit(&x0.view(), &y0.view(), None, &mut rng).unwrap();

        let x1 = Array2::from_shape_fn((4_096, 2), |(i, j)| (i + j) as f64 * 0.001);
        let y1 = Array2::from_shape_fn((4_096, 1), |(i, _)| (i as f64) * 0.01);
        sur.fit_append(&x1.view(), &y1.view(), None, &mut rng)
            .unwrap();

        let model = sur.model().expect("model");
        assert_eq!(
            indexed_rows(dir.path()),
            model.len(),
            "indexed_rows.bin must match num_obs after fit_append sync-before-fit"
        );
    }

    fn indexed_rows(dir: &std::path::Path) -> usize {
        std::fs::read(dir.join("indexed_rows.bin"))
            .ok()
            .and_then(|b| Some(u64::from_le_bytes(b.get(..8)?.try_into().ok()?) as usize))
            .unwrap_or(0)
    }

    #[test]
    fn first_bulk_disk_tell_defers_index_until_later_bulk_tell() {
        use ndarray::Array2;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(2, 2).unwrap(),
            ..ENNSurrogateConfig::new(
                crate::layout::EnnLayout::new(dir.path().to_path_buf(), false).unwrap(),
            )
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(7);
        let x = Array2::from_shape_fn((4_096, 2), |(i, j)| (i + j) as f64 * 0.001);
        let y = Array2::from_shape_fn((4_096, 1), |(i, _)| (i as f64) * 0.01);
        sur.fit_append(&x.view(), &y.view(), None, &mut rng)
            .unwrap();
        sur.wait_for_background_flush().unwrap();
        let n = sur.model().expect("model").len();
        assert!(
            indexed_rows(dir.path()) < n,
            "first bulk disk tell must leave the index short of {n} rows"
        );
        sur.fit_append(&x.view(), &y.view(), None, &mut rng)
            .unwrap();
        sur.wait_for_background_flush().unwrap();
        assert_eq!(indexed_rows(dir.path()), sur.model().expect("model").len());
    }

    #[test]
    fn fit_append_disk_streaming_skips_sync_when_params_exist() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(2, 2).unwrap(),
            ..ENNSurrogateConfig::new(
                crate::layout::EnnLayout::new(dir.path().to_path_buf(), false).unwrap(),
            )
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(11);
        let x0 = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y0 = array![[0.0], [1.0], [0.5]];
        sur.fit(&x0.view(), &y0.view(), None, &mut rng).unwrap();
        assert!(sur.params().is_some(), "initial fit must set params");

        let before = std::fs::metadata(dir.path().join("indexed_rows.bin"))
            .ok()
            .map(|m| m.len());
        for i in 0..20 {
            let x = array![[i as f64 * 0.01, 0.1]];
            let y = array![[i as f64 * 0.1]];
            sur.fit_append(&x.view(), &y.view(), None, &mut rng)
                .unwrap();
        }
        let after = std::fs::metadata(dir.path().join("indexed_rows.bin"))
            .ok()
            .map(|m| m.len());
        assert_eq!(
            before, after,
            "streaming one-row disk fit_append must not rewrite indexed_rows.bin"
        );
        assert_eq!(sur.model().expect("model").len(), 23);

        sur.wait_for_background_flush().unwrap();
        let after_wait = std::fs::metadata(dir.path().join("indexed_rows.bin"))
            .ok()
            .map(|m| m.len());
        assert_eq!(
            before, after_wait,
            "wait_for_background_flush must not force ensure_index_sync"
        );
    }

    #[test]
    fn refit_replaces_the_store_in_the_same_work_dir() {
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            fit_samples: FitSamples::Frozen,
            families: Some(vec![crate::likelihood::Likelihood::censored(-1.0, 10.0).unwrap()]),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(5);
        let x0 = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y0 = array![[0.0], [1.0], [0.5]];
        sur.fit(&x0.view(), &y0.view(), None, &mut rng).unwrap();
        let x1 = array![[0.2, 0.2], [0.8, 0.3]];
        let y1 = array![[3.0], [4.0]];
        sur.fit(&x1.view(), &y1.view(), None, &mut rng).unwrap();
        assert_eq!(sur.observation_count(), Some(2));
        assert_eq!(sur.observations_x().unwrap().unwrap(), x1);
    }

    #[test]
    fn clearing_a_bounded_store_allows_an_empty_restart() {
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            fit_samples: FitSamples::Frozen,
            families: Some(vec![crate::likelihood::Likelihood::censored(-1.0, 10.0).unwrap()]),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(5);
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y = array![[0.0], [1.0], [0.5]];
        sur.fit(&x.view(), &y.view(), None, &mut rng).unwrap();
        sur.clear_observations().unwrap();
        let (x_empty, y_empty) = (x.slice(ndarray::s![..0, ..]), y.slice(ndarray::s![..0, ..]));
        sur.fit(&x_empty, &y_empty, None, &mut rng).unwrap();
        assert_eq!(sur.observation_count(), Some(0));
    }

    #[test]
    fn a_new_surrogate_refuses_a_work_dir_that_already_holds_rows() {
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            fit_samples: FitSamples::Frozen,
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y = array![[0.0], [1.0], [0.5]];
        let mut rng = StdRng::seed_from_u64(5);
        let mut first = ENNSurrogate::new(config.clone());
        first.fit(&x.view(), &y.view(), None, &mut rng).unwrap();
        let err = ENNSurrogate::new(config)
            .fit(&x.view(), &y.view(), None, &mut rng)
            .unwrap_err();
        assert!(err.to_string().contains("work_dir"), "{err}");
    }

    #[test]
    fn clear_observations_disk_restarts_in_same_work_dir() {
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(2, 2).unwrap(),
            ..ENNSurrogateConfig::new(
                crate::layout::EnnLayout::new(dir.path().to_path_buf(), false).unwrap(),
            )
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(5);
        let x0 = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y0 = array![[0.0], [1.0], [0.5], [2.0]];
        sur.fit_append(&x0.view(), &y0.view(), None, &mut rng)
            .unwrap();
        sur.fit_append(
            &array![[0.5, 0.5]].view(),
            &array![[0.7]].view(),
            None,
            &mut rng,
        )
        .unwrap();
        let other = dir.path().join("not_bpann.txt");
        std::fs::write(&other, "keep").unwrap();

        sur.clear_observations().unwrap();
        assert!(sur.observation_count().is_none());

        let x1 = array![[0.2, 0.2], [0.8, 0.3], [0.4, 0.9]];
        let y1 = array![[3.0], [4.0], [5.0]];
        sur.fit_append(&x1.view(), &y1.view(), None, &mut rng)
            .unwrap();
        assert_eq!(sur.observation_count(), Some(3));
        let ys = sur.observations_y().unwrap().unwrap();
        assert_eq!(ys, y1);
        assert!(sur.predict(&array![[0.3, 0.3]].view()).unwrap().latent_mean()[[0, 0]].is_finite());
        assert_eq!(std::fs::read_to_string(&other).unwrap(), "keep");
    }

    #[test]
    fn surrogate_predict_under_y_bounds_is_the_latent_mean() {
        let bounds = vec![crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap()];
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(3, 4).unwrap(),
            families: Some(bounds),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.1], [0.9], [0.3], [0.7]];
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(3);
        sur.fit(&x.view(), &y.view(), None, &mut rng).unwrap();

        let x_query = array![[0.5, 0.5]];
        let pred = sur.predict(&x_query.view()).unwrap();
        let mu = pred.latent_mean()[[0, 0]];
        assert!(
            mu.is_finite() && pred.latent_se(crate::likelihood::Uncertainty::Total)[[0, 0]] > 0.0,
            "latent prediction: {mu}"
        );
        let mut rng = StdRng::seed_from_u64(1);
        let draws = sur.sample(&x_query.view(), 4, &mut rng).unwrap();
        assert_eq!(draws.shape(), &[4, 1, 1]);
        assert!(draws.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn surrogate_observation_row_and_batch_agree_under_y_bounds() {
        let bounds = vec![crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap()];
        let dir = tempfile::tempdir().unwrap();
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(3, 4).unwrap(),
            families: Some(bounds),
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [0.3], [0.7]];
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(3);
        sur.fit(&x.view(), &y.view(), None, &mut rng).unwrap();

        let batch = Surrogate::observations_y(&sur)
            .unwrap()
            .expect("observations");
        assert_eq!(batch.shape(), &[4, 1]);
        for i in 0..4 {
            let row = Surrogate::observation_row_y(&sur, i).unwrap();
            assert!(
                (row[[0]] - batch[[i, 0]]).abs() < 1e-12,
                "row {i}: row={} batch={}",
                row[[0]],
                batch[[i, 0]]
            );
            assert_eq!(batch[[i, 0]], y[[i, 0]], "observations are stored as given");
        }
    }

    fn fitted_sides(layout: EnnLayout, weights: Option<&[f64]>) -> Option<Array1<f64>> {
        let config = ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: crate::FitSamples::draw(2, 2).unwrap(),
            ..ENNSurrogateConfig::new(layout)
        };
        let mut sur = ENNSurrogate::new(config);
        let mut rng = StdRng::seed_from_u64(5);
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [0.5], [2.0]];
        sur.fit_append(&x.view(), &y.view(), None, &mut rng)
            .unwrap();
        if let Some(w) = weights {
            let FitState::Searched { model, .. } = &mut sur.state else {
                panic!("Draw config must reach the Searched state");
            };
            model.metric_set_weights(w, None).unwrap();
        }
        Surrogate::lengthscales(&sur)
    }

    #[test]
    fn fit_enables_auto_metric_like_fit_append() {
        let dir = tempfile::TempDir::new().unwrap();
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let y = array![[0.0], [1.0], [0.5], [2.0]];
        let seen = |name: &str, use_fit: bool| {
            let mut sur = ENNSurrogate::new(ENNSurrogateConfig {
                k: crate::NeighborCount::new(2).unwrap(),
                fit_samples: FitSamples::draw(2, 2).unwrap(),
                ..ENNSurrogateConfig::new(
                    crate::layout::EnnLayout::new(dir.path().join(name), true).unwrap(),
                )
            });
            let mut rng = StdRng::seed_from_u64(5);
            if use_fit {
                sur.fit(&x.view(), &y.view(), None, &mut rng).unwrap();
            } else {
                sur.fit_append(&x.view(), &y.view(), None, &mut rng)
                    .unwrap();
            }
            sur.model().unwrap().metric_snapshot().map(|s| s.num_seen)
        };
        let from_fit = seen("fit", true);
        assert!(from_fit.is_some(), "fit must enable the Auto metric");
        assert_eq!(from_fit, seen("append", false));
    }

    #[test]
    fn validate_rejects_ignored_or_out_of_range_tied_dims() {
        let dir = tempfile::tempdir().unwrap();
        assert!(
            ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
                .validate(2)
                .is_ok()
        );
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = ENNSurrogateConfig {
            tied_dims: vec![vec![0, 1]],
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let err = cfg.validate(2).unwrap_err();
        assert!(err.to_string().contains("requires weighting=True"), "{err}");
        cfg.layout =
            crate::layout::EnnLayout::new(std::path::PathBuf::from("/tmp/unused"), true).unwrap();
        cfg.validate(2).unwrap();
        assert!(cfg.validate(1).is_err());
        cfg.tied_dims = vec![vec![0], vec![0]];
        assert!(cfg.validate(2).is_err());
    }

    #[test]
    fn lengthscales_follow_auto_weights_only_under_disk_auto() {
        let dir = tempfile::TempDir::new().unwrap();
        let auto = |name: &str| crate::layout::EnnLayout::new(dir.path().join(name), true).unwrap();
        assert_eq!(
            fitted_sides(auto("a"), None).unwrap().to_vec(),
            vec![1.0, 1.0]
        );
        let s = fitted_sides(auto("b"), Some(&[1.0, 4.0])).unwrap();
        assert!(
            (s[0] - std::f64::consts::SQRT_2).abs() < 1e-12
                && (s[1] - 1.0 / std::f64::consts::SQRT_2).abs() < 1e-12
        );
        let dir = tempfile::tempdir().unwrap();
        assert!(fitted_sides(
            crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
            None
        )
        .is_none());
        let disk = crate::layout::EnnLayout::new(dir.path().join("disk"), false).unwrap();
        assert!(fitted_sides(disk, None).is_none());
        let unfitted = ENNSurrogate::new(ENNSurrogateConfig {
            ..ENNSurrogateConfig::new(auto("c"))
        });
        assert!(Surrogate::lengthscales(&unfitted).is_none());
    }

    #[test]
    fn restoring_a_store_with_other_families_is_rejected() {
        use crate::likelihood::Likelihood;
        let dir = tempfile::tempdir().unwrap();
        let cfg = |families: Option<Vec<Likelihood>>| ENNSurrogateConfig {
            k: crate::NeighborCount::new(2).unwrap(),
            fit_samples: FitSamples::Frozen,
            families,
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let y = array![[0.0], [2.0], [1.0]];
        let mut sur = ENNSurrogate::new(cfg(Some(vec![Likelihood::Poisson])));
        sur.fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(1))
            .unwrap();
        sur.flush_rows().unwrap();
        drop(sur);
        let err = ENNSurrogate::new(cfg(None)).restore_state(None).unwrap_err();
        assert!(err.to_string().contains("likelihood families"), "{err}");
        let mut same = ENNSurrogate::new(cfg(Some(vec![Likelihood::Poisson])));
        same.restore_state(None).unwrap();
        assert_eq!(same.families(), vec![Likelihood::Poisson]);
    }

    #[test]
    fn restore_uses_the_store_moments_not_the_saved_ones() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = || ENNSurrogateConfig {
            k: crate::NeighborCount::new(3).unwrap(),
            fit_samples: FitSamples::Frozen,
            ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
        };
        let x = Array2::from_shape_fn((200, 1), |(i, _)| i as f64);
        let y = Array2::from_shape_fn((200, 1), |(i, _)| 1e8 + ((i * 37) % 101) as f64 * 1e-4);
        let mut sur = ENNSurrogate::new(cfg());
        sur.fit(&x.view(), &y.view(), None, &mut StdRng::seed_from_u64(1)).unwrap();
        sur.flush_rows().unwrap();
        let fresh = sur.model().unwrap().y_scale().clone();
        drop(sur);
        let wrong = 1.0f64.to_bits();
        let legacy = format!("num_obs = 7\ny_sum = [{wrong}]\ny_sumsq = [{wrong}]\n");
        let saved: SurrogateState = toml::from_str(&legacy).unwrap();
        let mut restored = ENNSurrogate::new(cfg());
        restored.restore_state(Some(saved)).unwrap();
        assert_eq!(restored.model().unwrap().y_scale(), &fresh);
    }
}
