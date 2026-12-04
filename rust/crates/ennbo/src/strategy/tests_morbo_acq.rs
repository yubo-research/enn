//! Regression tests for Morbo acquisition / incumbent RNG contracts.

use super::{select_with_thompson, select_with_ucb};
use crate::config::{turbo_enn_config, InitStrategy, SurrogateConfig};
use crate::error::ENNError;
use crate::morbo_trust_region::{MorboTRSettings, Rescalarize};
use crate::optimizer::Optimizer;
use crate::strategy::Strategy;
use crate::distribution::ENNDistribution;
use crate::likelihood::Likelihood;
use crate::surrogate::{ENNSurrogateConfig, Surrogate};
use crate::trust_region::TRLengthConfig;
use crate::trust_region_config::TrustRegionConfig;
use approx::relative_eq;
use ndarray::{array, Array1, Array2, Array3, ArrayView2};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

struct TieSurrogate {
    sample_value: f64,
    mu: f64,
    se: f64,
}

impl Surrogate for TieSurrogate {
    fn fit(
        &mut self,
        _x: &ArrayView2<f64>,
        _y: &ArrayView2<f64>,
        _yvar: Option<&ArrayView2<f64>>,
        _rng: &mut dyn Rng,
    ) -> Result<(), ENNError> {
        Ok(())
    }

    fn predict(&self, x: &ArrayView2<f64>) -> Result<ENNDistribution, ENNError> {
        let n = x.nrows();
        let m = 2usize;
        ENNDistribution::new(
            vec![Likelihood::Gaussian; m],
            Array2::from_elem((n, m), self.mu).into_dyn(),
            Array2::from_elem((n, m), self.se).into_dyn(),
            Array2::zeros((n, m)).into_dyn(),
            None,
        )
    }

    fn sample(
        &self,
        x: &ArrayView2<f64>,
        num_samples: usize,
        _rng: &mut dyn Rng,
    ) -> Result<Array3<f64>, ENNError> {
        let n = x.nrows();
        let m = 2usize;
        Ok(Array3::from_elem((num_samples, n, m), self.sample_value))
    }

    fn lengthscales(&self) -> Option<Array1<f64>> {
        None
    }

    fn fit_append(
        &mut self,
        _x_new: &ArrayView2<f64>,
        _y_new: &ArrayView2<f64>,
        _yvar_new: Option<&ArrayView2<f64>>,
        _rng: &mut dyn Rng,
    ) -> Result<(), ENNError> {
        Err(ENNError::InvalidParameter(
            "fit_append not supported".into(),
        ))
    }
    fn fitted_num_metrics(&self) -> Option<usize> {
        None
    }
    fn observation_count(&self) -> Option<usize> {
        None
    }
    fn observation_row_x(&self, _idx: usize) -> Result<Array1<f64>, ENNError> {
        Err(ENNError::InvalidParameter("unsupported".into()))
    }
    fn observation_row_y(&self, _idx: usize) -> Result<Array1<f64>, ENNError> {
        Err(ENNError::InvalidParameter("unsupported".into()))
    }
    fn observations_y(&self) -> Result<Option<Array2<f64>>, ENNError> {
        Ok(None)
    }
    fn observations_x(&self) -> Result<Option<Array2<f64>>, ENNError> {
        Ok(None)
    }
    fn schedule_background_flush(&self) -> Result<(), ENNError> {
        Ok(())
    }
    fn wait_for_background_flush(&self) -> Result<(), ENNError> {
        Ok(())
    }
    fn release_observation_pages(&self) -> Result<(), ENNError> {
        Ok(())
    }
    fn clear_observations(&mut self) -> Result<(), ENNError> {
        Ok(())
    }
}

fn morbo_optimizer_scalarize_ready(seed: u64) -> Optimizer {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(seed);
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnRestart,
    });
    let mut opt = Optimizer::new_with_strategy(bounds, cfg, Strategy::turbo(), &mut rng).unwrap();
    let y_fit = array![[1.0, 2.0], [2.0, 1.0], [1.5, 1.5]];
    let y_inc = array![2.0, 1.0];
    let morbo = opt.trust_region_mut().morbo_mut().expect("morbo tr");
    morbo.set_num_arms(2);
    morbo.update_ranges_incremental(&y_fit.view()).unwrap();
    morbo
        .update_incumbent_only(&y_inc.view(), y_fit.nrows())
        .unwrap();
    opt
}

#[test]
fn morbo_thompson_tie_break_should_vary_with_rng() {
    let opt = morbo_optimizer_scalarize_ready(10);
    let x_cand = array![[0.11, 0.21], [0.12, 0.22], [0.13, 0.23], [0.14, 0.24],];
    let sur = TieSurrogate {
        sample_value: 1.0,
        mu: 0.0,
        se: 0.0,
    };
    let mut picks = Vec::new();
    for seed in 0..40u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let out = select_with_thompson(&opt, &sur, &x_cand.view(), 2, &mut rng).unwrap();
        picks.push(format!("{:.8},{:.8}", out[[0, 0]], out[[0, 1]]));
    }
    let unique: std::collections::HashSet<String> = picks.into_iter().collect();
    assert!(
        unique.len() > 1,
        "Morbo Thompson should break ties with rng (match Python argmax_random_tie)"
    );
}

#[test]
fn morbo_ucb_equal_scores_should_vary_with_rng() {
    let opt = morbo_optimizer_scalarize_ready(11);
    let x_cand = array![
        [0.11, 0.21],
        [0.12, 0.22],
        [0.13, 0.23],
        [0.14, 0.24],
        [0.15, 0.25],
        [0.16, 0.26],
    ];
    let sur = TieSurrogate {
        sample_value: 0.0,
        mu: 1.0,
        se: 0.0,
    };
    let mut picks = Vec::new();
    for seed in 0..40u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let out = select_with_ucb(&opt, &sur, &x_cand.view(), 2, 1.0, &mut rng).unwrap();
        picks.push(format!("{:.8},{:.8}", out[[0, 0]], out[[0, 1]]));
    }
    let unique: std::collections::HashSet<String> = picks.into_iter().collect();
    assert!(
        unique.len() > 1,
        "Morbo UCB should shuffle equal scores with rng (match Python permutation+argpartition)"
    );
}

#[test]
fn morbo_pareto_ask_after_multiobjective_tell() {
    let bounds = array![[-1.0, 1.0], [-1.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(14);
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg.acquisition = crate::config::AcquisitionConfig::Pareto;
    cfg.candidates.min_candidates = 32;
    cfg.candidates.max_candidates = 1_000_000_000;
    cfg.candidates.num_candidates_per_dim = 0;
    cfg.candidates.num_candidates_per_arm = 32;
    cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnRestart,
    });
    let mut opt = Optimizer::new_with_strategy(
        bounds,
        cfg,
        Strategy::hybrid(InitStrategy::LHD, 8),
        &mut rng,
    )
    .unwrap();
    let y_fit = array![
        [1.0, 0.5],
        [0.8, 0.9],
        [0.2, 0.3],
        [0.4, 0.7],
        [0.6, 0.2],
        [0.3, 0.8],
        [0.7, 0.4],
        [0.5, 0.6],
    ];
    for i in 0..4 {
        let x = opt.ask(2).unwrap();
        let y = y_fit.slice(ndarray::s![i * 2..i * 2 + 2, ..]);
        opt.tell(&x.view(), &y, None).unwrap();
    }
    let x_arms = opt.ask(2).unwrap();
    assert_eq!(x_arms.nrows(), 2);
    assert!(opt.trust_region().is_morbo());
}

#[test]
fn morbo_on_restart_rescalarize_via_ask_turbo() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(302);
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg.candidates.num_candidates_per_dim = 0;
    cfg.candidates.max_candidates = 1_000_000_000;
    cfg.candidates.num_candidates_per_arm = 32;
    cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnRestart,
    });
    let mut opt = Optimizer::new_with_strategy(
        bounds,
        cfg,
        Strategy::hybrid(InitStrategy::LHD, 8),
        &mut rng,
    )
    .unwrap();
    let y_fit = array![
        [1.0, 0.5],
        [0.8, 0.9],
        [0.2, 0.3],
        [0.4, 0.7],
        [0.6, 0.2],
        [0.3, 0.8],
        [0.7, 0.4],
        [0.5, 0.6],
    ];
    for i in 0..4 {
        let x = opt.ask(2).unwrap();
        let y = y_fit.slice(ndarray::s![i * 2..i * 2 + 2, ..]);
        opt.tell(&x.view(), &y, None).unwrap();
    }
    let w0 = opt
        .trust_region()
        .morbo()
        .expect("morbo tr")
        .weights()
        .to_owned();
    let _ = opt.ask(2).unwrap();
    let w1 = opt
        .trust_region()
        .morbo()
        .expect("morbo tr")
        .weights()
        .to_owned();
    assert!(relative_eq!(w0, w1, epsilon = 1e-12));
    opt.trust_region_mut().restart(Some(&mut rng));
    let w2 = opt
        .trust_region()
        .morbo()
        .expect("morbo tr")
        .weights()
        .to_owned();
    assert!(!relative_eq!(w1, w2, epsilon = 1e-12));
}

#[test]
fn morbo_on_propose_rescalarize_via_ask_turbo() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(301);
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg.candidates.num_candidates_per_dim = 0;
    cfg.candidates.max_candidates = 1_000_000_000;
    cfg.candidates.num_candidates_per_arm = 32;
    cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnPropose,
    });
    let mut opt = Optimizer::new_with_strategy(
        bounds,
        cfg,
        Strategy::hybrid(InitStrategy::LHD, 8),
        &mut rng,
    )
    .unwrap();
    let y_fit = array![
        [1.0, 0.5],
        [0.8, 0.9],
        [0.2, 0.3],
        [0.4, 0.7],
        [0.6, 0.2],
        [0.3, 0.8],
        [0.7, 0.4],
        [0.5, 0.6],
    ];
    for i in 0..4 {
        let x = opt.ask(2).unwrap();
        let y = y_fit.slice(ndarray::s![i * 2..i * 2 + 2, ..]);
        opt.tell(&x.view(), &y, None).unwrap();
    }
    let w0 = opt
        .trust_region()
        .morbo()
        .expect("morbo tr")
        .weights()
        .to_owned();
    let _ = opt.ask(2).unwrap();
    let w1 = opt
        .trust_region()
        .morbo()
        .expect("morbo tr")
        .weights()
        .to_owned();
    assert!(!relative_eq!(w0, w1, epsilon = 1e-12));
}

#[test]
fn kiss_tie_surrogate_type() {
    let sur = TieSurrogate {
        sample_value: 0.0,
        mu: 0.0,
        se: 1.0,
    };
    let x = array![[0.0, 0.0]];
    let pred = sur.predict(&x.view()).unwrap();
    assert_eq!(pred.latent_mean().shape(), &[1, 2]);
}

#[test]
fn morbo_ranges_natural_under_y_bounds_match_y_obs_sync() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(4242);
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg.surrogate = SurrogateConfig::ENN(ENNSurrogateConfig {
        k: crate::NeighborCount::new(3).unwrap(),
        fit_samples: crate::FitSamples::draw(4, 4).unwrap(),
        families: Some(vec![crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap(), crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap()]),
        ..ENNSurrogateConfig::new(crate::layout::EnnLayout::new(dir.path(), false).unwrap())
    });
    cfg.trust_region = TrustRegionConfig::Morbo(MorboTRSettings {
        num_metrics: 2,
        alpha: 0.05,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnRestart,
    });
    let mut opt = Optimizer::new_with_strategy(bounds, cfg, Strategy::turbo(), &mut rng).unwrap();
    let x = array![[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.5, 0.5],];
    let y = array![[0.1, 0.9], [0.9, 0.1], [0.2, 0.8], [0.5, 0.5],];
    opt.tell(&x.view(), &y.view(), None).unwrap();

    let morbo = opt.trust_region().morbo().expect("morbo");
    let ymin = morbo.y_min().expect("ymin").to_owned();
    let ymax = morbo.y_max().expect("ymax").to_owned();

    assert!(
        ymin[0] > 0.0 && ymin[0] < 0.3 && ymin[1] > 0.0 && ymin[1] < 0.3,
        "tell ranges not natural: ymin={ymin:?}"
    );
    assert!(
        ymax[0] > 0.7 && ymax[0] < 1.0 && ymax[1] > 0.7 && ymax[1] < 1.0,
        "tell ranges not natural: ymax={ymax:?}"
    );

    let y_all = opt.y_obs().expect("y_obs");
    opt.trust_region_mut().restart(Some(&mut rng));
    opt.trust_region_mut()
        .morbo_update_ranges_only(&y_all.view())
        .unwrap();
    let morbo2 = opt.trust_region().morbo().expect("morbo");
    let ymin2 = morbo2.y_min().expect("ymin").to_owned();
    let ymax2 = morbo2.y_max().expect("ymax").to_owned();
    assert!(
        relative_eq!(ymin, ymin2, epsilon = 1e-12) && relative_eq!(ymax, ymax2, epsilon = 1e-12),
        "restart sync ranges diverge from tell: tell=({ymin:?},{ymax:?}) sync=({ymin2:?},{ymax2:?})"
    );
}
