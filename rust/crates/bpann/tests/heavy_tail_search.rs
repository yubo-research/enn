//! Indexed kNN must match brute force when the data are not well spread:
//! a single huge outlier, or heavy-tailed coordinates. Leaf coordinates are
//! int16-quantised relative to the leaf box, so these are the inputs where
//! quantisation error is largest (see ops/lnn_invariants.md, section 2).
//! Neighbour sets must be exact and the nearest distance within 0.1%.
//! These stores are below the exact-scan cutoff, so every test here turns the
//! f64 scan off: otherwise the scan, not the quantised index, would answer.
use ennbo_bpann::lsm::profile::EXACT_SCAN_ENV;
use ennbo_bpann::BpannBackend;
use ndarray::Array2;
use rand::{RngExt, SeedableRng};
use rand::rngs::ChaCha8Rng;
use tempfile::TempDir;

fn brute_force(x: &Array2<f64>, q: &[f64], k: usize) -> Vec<(i64, f64)> {
    let mut d: Vec<(i64, f64)> = x
        .rows()
        .into_iter()
        .enumerate()
        .map(|(i, r)| (i as i64, r.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum()))
        .collect();
    d.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    d.truncate(k);
    d
}

fn assert_matches_brute_force(label: &str, x: Array2<f64>, queries: &Array2<f64>, k: usize) {
    std::env::set_var(EXACT_SCAN_ENV, "never");
    let dir = TempDir::new().unwrap();
    let n = x.nrows();
    let mut backend =
        BpannBackend::new(dir.path().to_path_buf(), x.clone(), Array2::zeros((n, 1)), None)
            .unwrap()
            .with_search_scope(ennbo_bpann::lsm::profile::SearchScope::Exhaustive);
    backend.ensure_index_sync().unwrap();
    let (dist2s, ids) = backend.search(&queries.view(), k, false).unwrap();
    let mut wrong = Vec::new();
    for (r, q) in queries.rows().into_iter().enumerate() {
        let want = brute_force(&x, q.as_slice().unwrap(), k);
        let mut got: Vec<i64> = ids.row(r).to_vec();
        let mut exp: Vec<i64> = want.iter().map(|w| w.0).collect();
        got.sort_unstable();
        exp.sort_unstable();
        let nn = want[0].1;
        let nn_err = (dist2s[[r, 0]] - nn).abs();
        if got != exp || nn_err > 1e-3 * nn + 1e-12 {
            wrong.push((r, ids.row(r).to_vec(), want, dist2s[[r, 0]]));
        }
    }
    assert!(
        wrong.is_empty(),
        "{label}: {} of {} queries differ from brute force; first: {:?}",
        wrong.len(),
        queries.nrows(),
        wrong.first()
    );
}

fn uniform(rng: &mut ChaCha8Rng, n: usize, d: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, d), |_| rng.random::<f64>())
}

#[test]
fn one_huge_outlier_does_not_change_the_neighbours_of_ordinary_points() {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    let mut x = uniform(&mut rng, 1000, 2);
    x[[0, 0]] = 1e6;
    let q = uniform(&mut rng, 300, 2);
    assert_matches_brute_force("outlier 1e6", x, &q, 1);
}

#[test]
fn heavy_tailed_coordinates_match_brute_force() {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let n = 4000;
    let cauchy = Array2::from_shape_fn((n, 3), |_| {
        (std::f64::consts::PI * (rng.random::<f64>() - 0.5)).tan()
    });
    let lognormal = Array2::from_shape_fn((n, 3), |_| {
        let (u, v): (f64, f64) = (rng.random::<f64>().max(1e-300), rng.random::<f64>());
        (3.0 * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()).exp()
    });
    for (label, x) in [("cauchy", cauchy), ("lognormal sigma=3", lognormal)] {
        let q = Array2::from_shape_fn((200, 3), |(i, j)| {
            x[[(i * 17) % n, j]] * (1.0 + 1e-3 * (rng.random::<f64>() - 0.5))
        });
        assert_matches_brute_force(label, x, &q, 10);
    }
}
