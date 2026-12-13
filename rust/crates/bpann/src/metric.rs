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
