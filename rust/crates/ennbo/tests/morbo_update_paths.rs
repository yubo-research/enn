use ennbo::morbo_trust_region::{MorboTRSettings, MorboTrustRegion, Rescalarize};
use ennbo::trust_region::TRLengthConfig;
use ndarray::array;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::str::FromStr;

#[test]
fn morbo_update_paths_and_incumbent_only() {
    assert_eq!(
        Rescalarize::from_str("on_restart").unwrap(),
        Rescalarize::OnRestart
    );
    assert_eq!(
        Rescalarize::from_str("on_propose").unwrap(),
        Rescalarize::OnPropose
    );
    assert!(Rescalarize::from_str("nope").is_err());

    let settings = MorboTRSettings {
        num_metrics: 2,
        alpha: 0.1,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnRestart,
    };
    let mut rng = StdRng::seed_from_u64(3);
    let mut tr = MorboTrustRegion::new(2, settings, &mut rng).unwrap();
    assert_eq!(tr.num_metrics(), 2);
    assert_eq!(tr.rescalarize(), Rescalarize::OnRestart);
    assert!(tr.y_min().is_none());
    assert!(tr.y_max().is_none());
    tr.set_num_arms(2);

    let empty = ndarray::Array2::<f64>::zeros((0, 2));
    tr.update_ranges_incremental(&empty.view()).unwrap();
    assert!(tr.y_min().is_none());

    let y1 = array![[0.0, 1.0], [1.0, 0.0]];
    let inc1 = array![0.0, 1.0];
    tr.update_ranges_incremental(&y1.view()).unwrap();
    tr.update_incumbent_only(&inc1.view(), 2).unwrap();
    let _ = tr.scalarize(&y1.view(), true).unwrap();
    let _ = tr.scalarize(&y1.view(), false).unwrap();
    assert!(tr.y_min().is_some());
    assert!(tr.y_max().is_some());

    let inc2 = array![0.9, 0.9];
    tr.update_ranges_incremental(&array![[0.9, 0.9]].view())
        .unwrap();
    tr.update_incumbent_only(&inc2.view(), 3).unwrap();
    tr.rescalarize_incumbent_under_weights(3).unwrap();

    let bad = array![1.0];
    assert!(tr.update_incumbent_only(&bad.view(), 3).is_err());
    assert!(tr.update_ranges_incremental(&array![[0.0]].view()).is_err());
    assert!(tr.update_incumbent_only(&inc2.view(), 2).is_err());
    tr.update_incumbent_only(&inc2.view(), 0).unwrap();

    let settings2 = MorboTRSettings {
        num_metrics: 2,
        alpha: 0.1,
        length: TRLengthConfig::default(),
        rescalarize: Rescalarize::OnPropose,
    };
    let mut tr2 = MorboTrustRegion::new(2, settings2, &mut rng).unwrap();
    tr2.set_num_arms(2);
    let y3 = array![[0.2, 0.3], [0.4, 0.5]];
    let inc3 = array![0.4, 0.5];
    tr2.update_ranges_incremental(&y3.view()).unwrap();
    tr2.update_incumbent_only(&inc3.view(), 2).unwrap();
    let center = array![0.5, 0.5];
    let ls = array![1.0, 1.0];
    let _ = tr2.compute_bounds_1d(&center.view(), Some(&ls.view()));
    assert!(!tr2.needs_restart());
    tr2.restart(None);
    tr2.restart(Some(&mut rng));
    assert!(tr2.update_incumbent_only(&array![0.0].view(), 2).is_err());
}

#[test]
fn lhd_only_builder_keeps_seed_budget_and_disables_surrogate() {
    let dir = tempfile::tempdir().unwrap();
    let layout = ennbo::EnnLayout::new(dir.path(), false).unwrap();
    let (config, n) = ennbo::OptimizerConfig::turbo_enn(layout)
        .lhd_only()
        .num_init(Some(8))
        .build()
        .unwrap();
    assert!(matches!(config.surrogate, ennbo::SurrogateConfig::None));
    assert!(matches!(
        config.trust_region,
        ennbo::TrustRegionConfig::Global
    ));
    assert!(matches!(
        config.acquisition,
        ennbo::AcquisitionConfig::Random
    ));
    assert_eq!(n, Some(8));
}
