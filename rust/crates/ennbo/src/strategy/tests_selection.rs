use super::{
    ask_init, ask_init_hybrid, ask_turbo, select_with_pareto, select_with_random,
    select_with_thompson, select_with_ucb, tell_common, tell_init, tell_turbo, InitStrategy,
    InitStrategyState, Strategy, TurboStrategyState,
};
use crate::config::{turbo_enn_config, turbo_zero_config, AcquisitionConfig};
use crate::optimizer::{Optimizer, Telemetry};
use ndarray::array;
use rand::rngs::StdRng;
use rand::SeedableRng;

#[test]
fn test_private_strategy_helpers_directly() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(77);
    let mut optimizer =
        Optimizer::new_with_strategy(bounds, turbo_zero_config(), Strategy::turbo(), &mut rng)
            .unwrap();

    let init_state = InitStrategyState::new(InitStrategy::Random, 3);
    let x_init = ask_init(&init_state, &mut optimizer, 2, &mut rng).unwrap();
    assert_eq!(x_init.nrows(), 2);

    let mut telemetry = Telemetry::default();
    let init_state_h = InitStrategyState::new(InitStrategy::LHD, 3);
    let x_init_h = ask_init_hybrid(&init_state_h, &mut optimizer, 2, &mut rng).unwrap();
    assert_eq!(x_init_h.nrows(), 2);

    let mut init_state2 = InitStrategyState::new(InitStrategy::LHD, 3);
    let y_init = array![[0.1], [0.2]];
    tell_init(
        &mut init_state2,
        &mut optimizer,
        &x_init_h.view(),
        &y_init.view(),
        None,
        &mut rng,
    )
    .unwrap();
    assert_eq!(init_state2.completed, 2);

    let x_turbo = ask_turbo(&mut optimizer, 2, &mut telemetry, &mut rng).unwrap();
    assert_eq!(x_turbo.nrows(), 2);
    let y_turbo = array![[0.3], [0.4]];
    tell_turbo(
        &mut optimizer,
        &x_turbo.view(),
        &y_turbo.view(),
        None,
        &mut telemetry,
        &mut rng,
    )
    .unwrap();
}

#[test]
fn test_thompson_sampling_uses_posterior_sample() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(42);

    let dir = tempfile::tempdir().unwrap();
    let mut cfg = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg.acquisition = AcquisitionConfig::Thompson;
    let mut optimizer =
        Optimizer::new_with_strategy(bounds, cfg, Strategy::turbo(), &mut rng).unwrap();

    let x_fit = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.8, 0.2], [0.5, 0.5]];
    let y_fit = array![[0.0], [1.0], [0.5], [0.4], [0.6]];
    optimizer.tell(&x_fit.view(), &y_fit.view(), None).unwrap();

    let tel_after_tell = optimizer.telemetry();
    assert!(
        tel_after_tell.dt_fit > 0.0,
        "dt_fit should be populated after surrogate fitting (regression test for B3)"
    );

    let tel_before_ask = optimizer.telemetry().clone();
    let _candidates = optimizer.ask(2).unwrap();
    let tel_after_ask = optimizer.telemetry();
    assert!(
        tel_after_ask.dt_sel > 0.0 || tel_after_ask.dt_sel != tel_before_ask.dt_sel,
        "dt_sel should be populated after arm selection (regression test for B3)"
    );

    let mut rng2 = StdRng::seed_from_u64(42);
    let dir = tempfile::tempdir().unwrap();
    let mut cfg2 = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg2.acquisition = AcquisitionConfig::Thompson;
    let mut optimizer2 = Optimizer::new_with_strategy(
        array![[0.0, 1.0], [0.0, 1.0]],
        cfg2,
        Strategy::turbo(),
        &mut rng2,
    )
    .unwrap();
    optimizer2.tell(&x_fit.view(), &y_fit.view(), None).unwrap();

    let _candidates1 = optimizer.ask(2).unwrap();
    let _candidates2 = optimizer2.ask(2).unwrap();
}

#[test]
fn test_hybrid_init_respects_strategy_type_random() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(123);

    let strategy = Strategy::hybrid(InitStrategy::Random, 4);
    let mut optimizer =
        Optimizer::new_with_strategy(bounds, turbo_zero_config(), strategy, &mut rng).unwrap();

    let x1 = optimizer.ask(2).unwrap();
    assert_eq!(x1.nrows(), 2);

    let y1 = array![[0.1], [0.2]];
    optimizer.tell(&x1.view(), &y1.view(), None).unwrap();

    let progress = optimizer.init_progress();
    assert!(progress.is_some(), "Should be in init phase");
    let (done, total) = progress.unwrap();
    assert_eq!(done, 2);
    assert_eq!(total, 4);

    let x2 = optimizer.ask(2).unwrap();
    let y2 = array![[0.3], [0.4]];
    optimizer.tell(&x2.view(), &y2.view(), None).unwrap();

    assert!(
        optimizer.init_progress().is_none(),
        "Should have exited init phase"
    );

    let x3 = optimizer.ask(2).unwrap();
    assert_eq!(x3.nrows(), 2);
}

#[test]
fn test_telemetry_populated_after_operations() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(99);

    let dir = tempfile::tempdir().unwrap();
    let mut cfg = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    cfg.acquisition = AcquisitionConfig::UCB { beta: 2.0 };
    let mut optimizer =
        Optimizer::new_with_strategy(bounds, cfg, Strategy::turbo(), &mut rng).unwrap();

    let tel0 = optimizer.telemetry();
    assert_eq!(tel0.dt_fit, 0.0);
    assert_eq!(tel0.dt_sel, 0.0);

    let x_fit = array![[0.0, 0.0], [1.0, 1.0], [0.5, 0.5]];
    let y_fit = array![[0.0], [1.0], [0.5]];
    optimizer.tell(&x_fit.view(), &y_fit.view(), None).unwrap();

    let tel1 = optimizer.telemetry();
    assert!(
        tel1.dt_fit > 0.0,
        "dt_fit should be > 0 after surrogate fitting, got {}",
        tel1.dt_fit
    );

    let _candidates = optimizer.ask(2).unwrap();

    let tel2 = optimizer.telemetry();
    assert!(
        tel2.dt_sel > 0.0,
        "dt_sel should be > 0 after arm selection, got {}",
        tel2.dt_sel
    );
}

#[test]
fn turbo_strategy_state_default_and_tell_common_paths() {
    let _: TurboStrategyState = TurboStrategyState;

    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(200);
    let mut opt_no_sur = Optimizer::new_with_strategy(
        bounds.clone(),
        turbo_zero_config(),
        Strategy::turbo(),
        &mut rng,
    )
    .unwrap();
    let x = array![[0.2, 0.3]];
    let y = array![[0.1]];
    tell_common(&mut opt_no_sur, &x.view(), &y.view(), None, None, &mut rng).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let mut opt_enn = Optimizer::new_with_strategy(
        bounds,
        turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap()),
        Strategy::turbo(),
        &mut rng,
    )
    .unwrap();
    let x2 = array![[0.0, 0.0], [1.0, 1.0]];
    let y2 = array![[0.0], [1.0]];
    let mut tel = Telemetry::default();
    tell_common(
        &mut opt_enn,
        &x2.view(),
        &y2.view(),
        None,
        Some(&mut tel),
        &mut rng,
    )
    .unwrap();
    assert!(tel.dt_fit > 0.0);
}

#[test]
fn ask_scores_full_configured_candidate_pool() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(201);
    let dir = tempfile::tempdir().unwrap();
    let mut config = turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap());
    let num_candidates = 37usize;
    config.candidates.num_candidates_per_dim = 0;
    config.candidates.max_candidates = 1_000_000_000;
    config.candidates.num_candidates_per_arm = num_candidates;
    let num_arms = 2usize;
    let expected_pool = config.candidates.num_candidates(2, num_arms);
    let mut opt =
        Optimizer::new_with_strategy(bounds, config, Strategy::turbo(), &mut rng).unwrap();
    let xf = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8]];
    let yf = array![[0.0], [1.0], [0.5]];
    opt.tell(&xf.view(), &yf.view(), None).unwrap();
    let _ = opt.ask(num_arms).unwrap();
    assert_eq!(
        opt.telemetry().num_candidates,
        expected_pool,
        "ask must score the full configured RAASP pool (no silent cap)"
    );
    assert!(
        expected_pool >= num_candidates * num_arms,
        "pool size must honor per-arm setting (got {expected_pool}, want at least {})",
        num_candidates * num_arms
    );
}

#[test]
fn select_with_functions_direct_smoke() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(202);
    let x_cand = array![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]];

    let out_r = select_with_random(&x_cand.view(), 2, &mut rng).unwrap();
    assert_eq!(out_r.nrows(), 2);

    let dir = tempfile::tempdir().unwrap();
    let mut opt = Optimizer::new_with_strategy(
        bounds,
        turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap()),
        Strategy::turbo(),
        &mut rng,
    )
    .unwrap();
    let xf = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8]];
    let yf = array![[0.0], [1.0], [0.5]];
    opt.tell(&xf.view(), &yf.view(), None).unwrap();
    let sur = opt.surrogate().expect("enn surrogate");

    let out_ts = select_with_thompson(&opt, sur, &x_cand.view(), 2, &mut rng).unwrap();
    assert_eq!(out_ts.nrows(), 2);

    let out_ucb = select_with_ucb(&opt, sur, &x_cand.view(), 2, 1.0, &mut rng).unwrap();
    assert_eq!(out_ucb.nrows(), 2);

    let out_pf = select_with_pareto(sur, &x_cand.view(), 2, &mut rng).unwrap();
    assert_eq!(out_pf.nrows(), 2);
}

#[test]
fn select_with_pareto_scores_natural_mean_and_width_under_censoring() {
    use crate::acquisition::ParetoAcquisition;
    use crate::config::{ConfigOverrides, SurrogateConfig};
    use crate::optimizer_factory::create_optimizer_enn_with_overrides;

    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let overrides = ConfigOverrides {
        enn: Some(crate::EnnOverrides {
            families: Some(vec![crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap()]),
            ..Default::default()
        }),
        acquisition: Some(AcquisitionConfig::Pareto),
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let mut opt = create_optimizer_enn_with_overrides(
        bounds,
        crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
        Some(3),
        Some(0),
        0,
        Some(&overrides),
    )
    .unwrap();
    if let SurrogateConfig::ENN(enn) = &opt.config().surrogate {
        assert!(enn.families.is_some());
    }
    let xf = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.7, 0.3]];
    let yf = array![[0.1], [0.9], [0.4], [0.6]];
    opt.tell(&xf.view(), &yf.view(), None).unwrap();
    let sur = opt.surrogate().expect("enn surrogate");
    let x_cand = array![
        [0.1, 0.2],
        [0.3, 0.4],
        [0.5, 0.6],
        [0.7, 0.8],
        [0.15, 0.85],
        [0.55, 0.25]
    ];
    let mut rng_a = StdRng::seed_from_u64(404);
    let mut rng_b = StdRng::seed_from_u64(404);
    let out = select_with_pareto(sur, &x_cand.view(), 2, &mut rng_a).unwrap();
    let pred = sur.predict(&x_cand.view()).unwrap();
    let width = pred
        .confidence_width(super::select::PARETO_LEVEL, crate::likelihood::Uncertainty::Epistemic)
        .unwrap();
    let center = crate::distribution::as_matrix(pred.mean()).unwrap();
    let width = crate::distribution::as_matrix(width).unwrap();
    let idx = ParetoAcquisition::new()
        .select(&center.view(), &width.view(), 2, &mut rng_b)
        .unwrap();
    let expected = x_cand.select(ndarray::Axis(0), &idx);
    assert_eq!(
        out, expected,
        "Pareto must rank the natural-scale mean and epistemic width"
    );
}

#[test]
fn select_with_thompson_scores_latent_draws_under_censoring() {
    use crate::config::ConfigOverrides;
    use crate::optimizer_factory::create_optimizer_enn_with_overrides;

    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let overrides = ConfigOverrides {
        enn: Some(crate::EnnOverrides {
            families: Some(vec![crate::likelihood::Likelihood::censored(0.0, 1.0).unwrap()]),
            ..Default::default()
        }),
        acquisition: Some(AcquisitionConfig::Thompson),
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let mut opt = create_optimizer_enn_with_overrides(
        bounds,
        crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
        Some(3),
        Some(0),
        0,
        Some(&overrides),
    )
    .unwrap();
    let xf = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.7, 0.3]];
    let yf = array![[0.1], [0.9], [0.4], [0.6]];
    opt.tell(&xf.view(), &yf.view(), None).unwrap();
    let sur = opt.surrogate().expect("enn surrogate");
    let x_cand = array![[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]];
    let mut rng_sel = StdRng::seed_from_u64(606);
    let out = select_with_thompson(&opt, sur, &x_cand.view(), 2, &mut rng_sel).unwrap();
    assert_eq!(out.nrows(), 2);

    let n_cand = x_cand.nrows();
    let mut rng_full = StdRng::seed_from_u64(606);
    let samples = sur.sample(&x_cand.view(), 2, &mut rng_full).unwrap();
    let mut flat = ndarray::Array2::zeros((2 * n_cand, 1));
    for arm in 0..2 {
        for i in 0..n_cand {
            flat[[arm * n_cand + i, 0]] = samples[[arm, i, 0]];
        }
    }
    let nat = flat;
    let mut expected_idx = Vec::with_capacity(2);
    for arm in 0..2 {
        let arm_scores: Vec<f64> = (0..n_cand).map(|i| nat[[arm * n_cand + i, 0]]).collect();
        expected_idx.push(crate::util::argmax_random_tie(&arm_scores, &mut rng_full));
    }
    let expected = x_cand.select(ndarray::Axis(0), &expected_idx);
    assert_eq!(
        out, expected,
        "scalar Thompson must per-draw-argmax latent samples; idx={expected_idx:?}"
    );
}

#[test]
fn select_with_ucb_picks_the_largest_mu_plus_beta_epistemic_se() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0]];
    let mut rng = StdRng::seed_from_u64(31);
    let dir = tempfile::tempdir().unwrap();
    let mut opt = Optimizer::new_with_strategy(
        bounds,
        turbo_enn_config(crate::layout::EnnLayout::new(dir.path(), false).unwrap()),
        Strategy::turbo(),
        &mut rng,
    )
    .unwrap();
    let xf = array![[0.0, 0.0], [1.0, 1.0], [0.2, 0.8], [0.9, 0.1], [0.5, 0.5]];
    let yf = array![[0.0], [1.0], [0.5], [0.2], [0.7]];
    opt.tell(&xf.view(), &yf.view(), None).unwrap();
    let sur = opt.surrogate().expect("enn surrogate");
    let mut x_cand = ndarray::Array2::from_shape_fn((40, 2), |(i, j)| {
        ((i * 7 + j * 13) % 40) as f64 / 40.0
    });
    x_cand.row_mut(0).assign(&array![1.0, 1.0]);
    let beta = 10.0;
    let pred = sur.predict(&x_cand.view()).unwrap();
    let f = pred.latent_mean().clone();
    let s = pred.latent_se(crate::likelihood::Uncertainty::Epistemic);
    let score = |sign: f64| -> usize {
        let v: Vec<f64> = (0..40).map(|i| f[[i, 0]] + sign * beta * s[[i, 0]]).collect();
        (0..40).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
    };
    let best = score(1.0);
    assert_ne!(best, score(-1.0), "the fixture must separate UCB from LCB");
    let out = select_with_ucb(&opt, sur, &x_cand.view(), 1, beta, &mut rng).unwrap();
    assert_eq!(out.row(0), x_cand.row(best), "UCB must rank by the upper bound");
}
