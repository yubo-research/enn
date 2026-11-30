use std::path::Path;

use ndarray::Array1;
use serde::{Deserialize, Serialize};

use crate::error::ENNError;

pub(crate) const Y_MOMENTS_FILE: &str = "y_moments.json";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct YMoments {
    pub num_obs: usize,
    pub y_sum: Vec<f64>,
    pub y_sumsq: Vec<f64>,
}

impl YMoments {
    pub(crate) fn of(num_obs: usize, y_sum: &Array1<f64>, y_sumsq: &Array1<f64>) -> Self {
        Self { num_obs, y_sum: y_sum.to_vec(), y_sumsq: y_sumsq.to_vec() }
    }

    pub(crate) fn load(work_dir: &Path, n: usize, num_metrics: usize) -> Option<Self> {
        let saved: Self = ennbo_bpann::bpann_read_json(&work_dir.join(Y_MOMENTS_FILE)).ok().flatten()?;
        let fits = saved.num_obs <= n && saved.y_sum.len() == num_metrics && saved.y_sumsq.len() == num_metrics;
        fits.then_some(saved)
    }

    pub(crate) fn save(&self, work_dir: &Path) -> Result<(), ENNError> {
        ennbo_bpann::bpann_write_json(&work_dir.join(Y_MOMENTS_FILE), self)
            .map_err(|e| ENNError::InvalidParameter(format!("y moments: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn saved_moments_round_trip_and_reject_inconsistent_stores() {
        let dir = tempfile::tempdir().unwrap();
        let m = YMoments::of(5, &array![1.5, -0.1], &array![3.25, 1e-17]);
        m.save(dir.path()).unwrap();
        assert_eq!(YMoments::load(dir.path(), 5, 2), Some(m.clone()));
        assert_eq!(YMoments::load(dir.path(), 9, 2), Some(m));
        assert_eq!(YMoments::load(dir.path(), 4, 2), None);
        assert_eq!(YMoments::load(dir.path(), 5, 3), None);
        std::fs::write(dir.path().join(Y_MOMENTS_FILE), "{").unwrap();
        assert_eq!(YMoments::load(dir.path(), 5, 2), None);
    }
}
