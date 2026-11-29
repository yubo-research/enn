use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::lsm_refresh::{staleness, STALE};
use super::lsm_tests::{build, exact};
use super::O1Store;

#[test]
fn staleness_ignores_a_uniform_rescale_and_sees_an_axis_drop() {
    assert!(staleness(&[1.0, 2.0, 4.0], &[3.0, 6.0, 12.0]) < 1e-12);
    let s = staleness(&[1.0, 1.0, 1.0], &[1.0, 1.0, 10.0]);
    assert!((s - 0.9).abs() < 1e-12, "{s}");
}

#[test]
fn a_paced_kd_store_refreshes_runs_left_stale_by_a_metric_change() {
    std::env::set_var("ENN_LSM_LAYOUT", "kd");
    std::env::set_var("ENN_LSM_BOX", "raw");
    std::env::set_var("ENN_LSM_STEP", "1");
    let d = 4;
    let (dir, mut store, x) = build(3000, d, 5);
    let scale = [1.0, 1.0, 1.0, 10.0];
    store.set_metric_scale(&ndarray::Array1::from(scale.to_vec()), true).unwrap();
    let mut rng = StdRng::seed_from_u64(6);
    let more = Array2::from_shape_fn((1200, d), |_| rng.gen::<f64>());
    let y = Array2::from_shape_fn((1200, 1), |(i, _)| more[[i, 0]]);
    for s in (0..1200).step_by(100) {
        let e = s + 100;
        store.append_rows(&more.slice(ndarray::s![s..e, ..]), &y.slice(ndarray::s![s..e, ..]), None).unwrap();
    }
    while store.maintain_index(usize::MAX).unwrap() > 0 {}
    let meta: super::lsm::LsmMeta = ennbo_bpann::bpann_read_json(&dir.path().join(super::lsm::LSM_META)).unwrap().unwrap();
    assert!(meta.stats.refreshes >= 1, "no refresh: {:?}", meta.stats);
    let fresh = meta.runs.iter().filter(|r| staleness(&r.frame.scale, &scale) < STALE).count();
    assert!(fresh * 2 > meta.runs.len(), "most runs use the current frame");
    store.set_probe_budget(1, usize::MAX).unwrap();
    let all = ndarray::concatenate![ndarray::Axis(0), x, more];
    let w: Vec<f64> = scale.iter().map(|s| 1.0 / (s * s)).collect();
    let q = Array2::from_shape_fn((10, d), |_| rng.gen::<f64>());
    let (_, idx) = store.search(&q.view(), 10, false).unwrap();
    let scaled = Array2::from_shape_fn(all.dim(), |(i, j)| all[[i, j]] * w[j].sqrt());
    for i in 0..q.nrows() {
        let qs: Vec<f64> = (0..d).map(|j| q[[i, j]] * w[j].sqrt()).collect();
        assert_eq!(idx.row(i).to_vec(), exact(&scaled, &qs, 10), "query {i}");
    }
    let _: &O1Store = &store;
}
