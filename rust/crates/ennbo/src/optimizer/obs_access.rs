use ndarray::{Array1, Array2};

use super::Optimizer;
use crate::error::ENNError;

pub struct ObsAccess<'a> {
    opt: &'a Optimizer,
}

impl<'a> ObsAccess<'a> {
    pub(crate) fn new(opt: &'a Optimizer) -> Self {
        Self { opt }
    }

    pub fn observations_empty(&self) -> bool {
        self.opt.obs_count() == 0
    }

    pub fn obs_row_x(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        if let Some(surrogate) = self.opt.surrogate() {
            return surrogate.observation_row_x(idx);
        }
        self.opt.fallback_x.get(idx).cloned().ok_or_else(|| {
            ENNError::InvalidParameter(format!("observation index {idx} out of range"))
        })
    }

    pub fn obs_row_y(&self, idx: usize) -> Result<Array1<f64>, ENNError> {
        if let Some(surrogate) = self.opt.surrogate() {
            return surrogate.observation_row_y(idx);
        }
        self.opt.fallback_y.get(idx).cloned().ok_or_else(|| {
            ENNError::InvalidParameter(format!("observation index {idx} out of range"))
        })
    }

    pub(crate) fn y_obs_warped(&self) -> Option<Array2<f64>> {
        if let Some(surrogate) = self.opt.surrogate() {
            let y_nat = surrogate.observations_y().ok().flatten()?;
            return surrogate.warp_observations_y(&y_nat.view()).ok();
        }
        if self.opt.fallback_y.is_empty() {
            return None;
        }
        Some(build_obs_array2(&self.opt.fallback_y))
    }
}

pub fn build_obs_array2(vecs: &[Array1<f64>]) -> Array2<f64> {
    let n = vecs.len();
    let d = vecs[0].len();
    let mut result = Array2::zeros((n, d));
    for (i, v) in vecs.iter().enumerate() {
        for j in 0..d {
            result[[i, j]] = v[j];
        }
    }
    result
}

impl Optimizer {
    pub fn obs_access(&self) -> ObsAccess<'_> {
        ObsAccess::new(self)
    }

    pub(crate) fn x_obs_unit(&self) -> Option<Array2<f64>> {
        if let Some(surrogate) = self.surrogate.as_ref() {
            return surrogate.observations_x().ok().flatten();
        }
        if self.fallback_x.is_empty() {
            return None;
        }
        Some(build_obs_array2(&self.fallback_x))
    }
}
