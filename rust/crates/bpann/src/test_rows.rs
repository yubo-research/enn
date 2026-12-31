use ndarray::Array2;
use rand::rngs::ChaCha8Rng;
use rand::{RngExt, SeedableRng};

use crate::distance::ScaledMetric;

pub(crate) fn uniform(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Array2::from_shape_fn((n, d), |_| rng.random::<f64>())
}

pub(crate) fn numbered(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 1), |(i, _)| i as f64)
}

pub(crate) fn sorted_distances(x: &Array2<f64>, query: &[f64], metric: &ScaledMetric) -> Vec<(f64, i64)> {
    let dist = |i: usize| metric.sq_dist(query, x.row(i).to_slice().unwrap());
    let mut all: Vec<(f64, i64)> = (0..x.nrows()).map(|i| (dist(i), i as i64)).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    all
}
