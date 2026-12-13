use ndarray::Array1;

use crate::bpann_backend::BpannBackend;
use crate::distance::ScaledMetric;
use crate::error::BpannError;
use crate::store_file::{bpann_read_json, bpann_write_json};

pub use crate::observation::METRIC_MARKER_FILE;

impl BpannBackend {
    fn validate_metric_scale(&self, x_scale: &Array1<f64>) -> Result<(), BpannError> {
        if x_scale.len() != self.num_dim {
            return Err(BpannError::InvalidShape {
                expected: vec![self.num_dim],
                got: vec![x_scale.len()],
            });
        }
        if !x_scale.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(BpannError::InvalidParameter(
                "metric x_scale entries must be finite and > 0".to_string(),
            ));
        }
        Ok(())
    }

    fn write_metric_marker(&self, x_scale: &[f64]) -> Result<(), BpannError> {
        let marker = ScaleMarker::Bits {
            x_scale_bits: x_scale.iter().map(|v| v.to_bits()).collect(),
        };
        bpann_write_json(&self.work_dir.join(METRIC_MARKER_FILE), &marker)
    }

    pub fn rescale_metric(&mut self, x_scale: &Array1<f64>) -> Result<(), BpannError> {
        self.validate_metric_scale(x_scale)?;
        self.write_metric_marker(x_scale.as_slice().unwrap())?;
        self.metric = ScaledMetric::scaled(x_scale.as_slice().unwrap());
        Ok(())
    }

    pub(crate) fn load_metric_marker(&mut self) -> Result<bool, BpannError> {
        let marker = self.work_dir.join(METRIC_MARKER_FILE);
        let Some(marker) = bpann_read_json::<ScaleMarker>(&marker)? else {
            return Ok(false);
        };
        let x_scale = Array1::from(marker.into_scale());
        self.validate_metric_scale(&x_scale)?;
        self.metric = ScaledMetric::scaled(x_scale.as_slice().unwrap());
        Ok(true)
    }

    pub fn metric_scale(&self) -> Option<&[f64]> {
        self.metric.scale()
    }

    pub fn stale_index_rows(&self) -> usize {
        self.lsm.stale_rows(&self.metric)
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum ScaleMarker {
    Bits { x_scale_bits: Vec<u64> },
    Plain(Vec<f64>),
}

impl ScaleMarker {
    fn into_scale(self) -> Vec<f64> {
        match self {
            ScaleMarker::Bits { x_scale_bits } => {
                x_scale_bits.into_iter().map(f64::from_bits).collect()
            }
            ScaleMarker::Plain(x_scale) => x_scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rand::{RngExt, SeedableRng};
    use rand::rngs::ChaCha8Rng;
    use tempfile::TempDir;

    fn random_rows(n: usize, d: usize, seed: u64) -> Array2<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Array2::from_shape_fn((n, d), |_| rng.random::<f64>())
    }

    fn backend_with_rows(dir: &TempDir, x: &Array2<f64>) -> BpannBackend {
        let y = Array2::zeros((x.nrows(), 1));
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), x.ncols(), 1)
            .unwrap()
            .with_search_scope(crate::lsm::profile::SearchScope::Exhaustive);
        for lo in (0..x.nrows()).step_by(1500) {
            let hi = (lo + 1500).min(x.nrows());
            b.append_rows(
                &x.slice(ndarray::s![lo..hi, ..]),
                &y.slice(ndarray::s![lo..hi, ..]),
                None,
            )
            .unwrap();
            b.ensure_index_sync().unwrap();
        }
        b
    }

    #[test]
    fn rescale_before_or_after_the_first_search_gives_exact_neighbors() {
        let x = random_rows(3000, 4, 11);
        let scale = Array1::from(vec![0.2, 1.0, 3.0, 0.7]);
        let q = random_rows(20, 4, 12);
        let dir_a = TempDir::new().unwrap();
        let mut a = backend_with_rows(&dir_a, &x);
        let _ = a.search(&q.view(), 5, false).unwrap();
        a.rescale_metric(&scale).unwrap();
        let (_, ia) = a.search(&q.view(), 5, false).unwrap();
        let dir_b = TempDir::new().unwrap();
        let mut b = backend_with_rows(&dir_b, &x);
        b.rescale_metric(&scale).unwrap();
        let (_, ib) = b.search(&q.view(), 5, false).unwrap();
        assert!(dir_a.path().join(METRIC_MARKER_FILE).exists());
        for r in 0..q.nrows() {
            let mut d: Vec<(f64, i64)> = (0..x.nrows())
                .map(|i| {
                    let s: f64 = (0..4)
                        .map(|j| ((q[[r, j]] - x[[i, j]]) / scale[j]).powi(2))
                        .sum();
                    (s, i as i64)
                })
                .collect();
            d.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap());
            let exact: Vec<i64> = d.iter().take(5).map(|t| t.1).collect();
            assert_eq!(ia.row(r).to_vec(), exact);
            assert_eq!(ib.row(r).to_vec(), exact);
        }
    }

    fn assert_exact_top5(
        b: &mut BpannBackend,
        x: &Array2<f64>,
        n: usize,
        scale: &[f64],
        q: &Array2<f64>,
    ) {
        let (_, ids) = b.search(&q.view(), 5, false).unwrap();
        for r in 0..q.nrows() {
            let mut d: Vec<(f64, i64)> = (0..n)
                .map(|i| {
                    let s: f64 = (0..x.ncols())
                        .map(|j| ((q[[r, j]] - x[[i, j]]) / scale[j]).powi(2))
                        .sum();
                    (s, i as i64)
                })
                .collect();
            d.sort_by(|u, v| u.0.total_cmp(&v.0));
            assert_eq!(
                ids.row(r).to_vec(),
                d.iter().take(5).map(|t| t.1).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn large_metric_change_gives_exact_neighbors_while_rows_keep_arriving() {
        let (n0, scale) = (12_000, [0.3, 1.0, 2.5]);
        let x = random_rows(n0 + n0 / 8, 3, 21);
        let q = random_rows(10, 3, 22);
        let dir = TempDir::new().unwrap();
        let mut b = backend_with_rows(&dir, &x.slice(ndarray::s![..n0, ..]).to_owned());
        b.rescale_metric(&Array1::from(scale.to_vec())).unwrap();
        assert_exact_top5(&mut b, &x, n0, &scale, &q);
        let y = Array2::zeros((500, 1));
        let mut n = n0;
        while n + 500 <= x.nrows() {
            assert_exact_top5(&mut b, &x, n, &scale, &q);
            b.append_rows(&x.slice(ndarray::s![n..n + 500, ..]), &y.view(), None)
                .unwrap();
            b.ensure_index_sync().unwrap();
            n += 500;
        }
        assert_exact_top5(&mut b, &x, n, &scale, &q);
    }

    fn budgeted_recall(b: &BpannBackend, x: &Array2<f64>, n: usize, scale: &[f64], q: &Array2<f64>) -> f64 {
        let (_, ids) = b.search(&q.view(), 5, false).unwrap();
        let mut hits = 0;
        for r in 0..q.nrows() {
            let mut d: Vec<(f64, i64)> = (0..n)
                .map(|i| {
                    let s: f64 = (0..x.ncols()).map(|j| ((q[[r, j]] - x[[i, j]]) / scale[j]).powi(2)).sum();
                    (s, i as i64)
                })
                .collect();
            d.select_nth_unstable_by(4, |u, v| u.0.total_cmp(&v.0));
            hits += d[..5].iter().filter(|t| ids.row(r).iter().any(|&g| g == t.1)).count();
        }
        hits as f64 / (5 * q.nrows()) as f64
    }

    #[test]
    fn runs_built_under_an_old_scale_are_rebuilt_little_by_little_as_rows_arrive() {
        let (n0, d, batch) = (16_000, 6, 100);
        let scale = [1.0, 1.0, 1000.0, 1000.0, 1000.0, 1000.0];
        let x = random_rows(2 * n0, d, 31);
        let q = random_rows(100, d, 32);
        let y = Array2::zeros((x.nrows(), 1));
        let dir = TempDir::new().unwrap();
        let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), d, 1).unwrap();
        b.append_rows(&x.slice(ndarray::s![..n0, ..]), &y.slice(ndarray::s![..n0, ..]), None).unwrap();
        b.ensure_index_sync().unwrap();
        b.rescale_metric(&Array1::from(scale.to_vec())).unwrap();
        assert_eq!(b.stale_index_rows(), n0);
        let stale_recall = budgeted_recall(&b, &x, n0, &scale, &q);
        let mut n = n0;
        while b.stale_index_rows() > 0 && n < x.nrows() {
            b.append_rows(&x.slice(ndarray::s![n..n + batch, ..]), &y.slice(ndarray::s![n..n + batch, ..]), None)
                .unwrap();
            n += batch;
        }
        let fresh_recall = budgeted_recall(&b, &x, n, &scale, &q);
        eprintln!("stale recall {stale_recall:.3} fresh recall {fresh_recall:.3} after {} added rows", n - n0);
        assert_eq!(b.stale_index_rows(), 0, "stale rows left after {} added rows", n - n0);
        assert!(n - n0 > batch, "the rebuild must be spread over several adds");
        assert!(fresh_recall > stale_recall + 0.3, "stale {stale_recall:.3} fresh {fresh_recall:.3}");
    }

    #[test]
    fn the_scale_each_run_was_built_under_survives_reopen() {
        let x = random_rows(6000, 3, 41);
        let dir = TempDir::new().unwrap();
        let mut b = backend_with_rows(&dir, &x.slice(ndarray::s![..3000, ..]).to_owned());
        b.rescale_metric(&Array1::from(vec![0.1, 1.0, 8.0])).unwrap();
        let y = Array2::zeros((500, 1));
        let mut n = 3000;
        while b.stale_index_rows() > 0 {
            b.append_rows(&x.slice(ndarray::s![n..n + 500, ..]), &y.view(), None).unwrap();
            n += 500;
        }
        b.persist_index_to_disk().unwrap();
        drop(b);
        let reopened = BpannBackend::reopen(dir.path().to_path_buf()).unwrap();
        assert_eq!(reopened.len(), n);
        assert_eq!(reopened.stale_index_rows(), 0);
    }

    #[test]
    fn rejects_bad_scale_and_restores_on_reopen() {
        let x = random_rows(50, 2, 3);
        let dir = TempDir::new().unwrap();
        let mut b = backend_with_rows(&dir, &x);
        assert!(b.rescale_metric(&Array1::from(vec![1.0])).is_err());
        assert!(b.rescale_metric(&Array1::from(vec![1.0, 0.0])).is_err());
        let scale = Array1::from(vec![1.0, 2.0]);
        assert_eq!(b.metric_scale(), None);
        b.rescale_metric(&scale).unwrap();
        drop(b);
        let reopened = BpannBackend::reopen(dir.path().to_path_buf()).unwrap();
        assert_eq!(reopened.metric_scale(), Some(scale.as_slice().unwrap()));
        assert_eq!(reopened.len(), 50);
    }

    #[test]
    fn reopen_without_a_learned_metric_restores_nothing() {
        let dir = TempDir::new().unwrap();
        drop(backend_with_rows(&dir, &random_rows(50, 2, 3)));
        let reopened = BpannBackend::reopen(dir.path().to_path_buf()).unwrap();
        assert_eq!(reopened.metric_scale(), None);
    }

    #[test]
    fn invalid_persisted_metric_scale_is_rejected_on_reopen() {
        let dir = TempDir::new().unwrap();
        drop(backend_with_rows(&dir, &random_rows(50, 2, 3)));
        bpann_write_json(&dir.path().join(METRIC_MARKER_FILE), &vec![1.0]).unwrap();
        assert!(BpannBackend::reopen(dir.path().to_path_buf()).is_err());
    }
}
