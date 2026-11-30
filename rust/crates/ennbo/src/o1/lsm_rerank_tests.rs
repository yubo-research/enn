use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::lsm_tests::{build, exact};
use super::O1Store;

fn recall(store: &mut O1Store, x: &Array2<f64>, q: &Array2<f64>, budget: usize) -> f64 {
    store.set_probe_budget(1, budget).unwrap();
    let (_, idx) = store.search(&q.view(), 10, false).unwrap();
    let hits: usize = (0..q.nrows())
        .map(|i| {
            let want = exact(x, &q.row(i).to_vec(), 10);
            idx.row(i).iter().filter(|j| want.contains(j)).count()
        })
        .sum();
    hits as f64 / (10 * q.nrows()) as f64
}

#[test]
fn lsm_rerank_is_exact_without_budget_and_keeps_recall_at_small_budget() {
    std::env::set_var("ENN_LSM_LAYOUT", "kd");
    std::env::set_var("ENN_LSM_BOX", "raw");
    let (n, d) = (20000, 4);
    let (dir, store, x) = build(n, d, 5);
    drop(store);
    let mut store = O1Store::open_forest(dir.path().to_path_buf(), d, 1).unwrap();
    let mut rng = StdRng::seed_from_u64(9);
    let q = Array2::from_shape_fn((40, d), |_| rng.gen::<f64>());
    assert_eq!(recall(&mut store, &x, &q, usize::MAX), 1.0);
    let small = recall(&mut store, &x, &q, 300);
    assert!(small >= 0.8, "recall {small} at budget 300");
}
