use ndarray::{Array2, ArrayView2};

use super::Optimizer;
use crate::error::ENNError;
use crate::surrogate::Surrogate;

impl Optimizer {
    pub(crate) fn refresh_fit(&mut self) -> Result<Option<f64>, ENNError> {
        let start = std::time::Instant::now();
        let updated = match self.surrogate.as_mut() {
            Some(surrogate) => surrogate.refresh_fit()?,
            None => false,
        };
        Ok(updated.then(|| start.elapsed().as_secs_f64()))
    }

    pub(crate) fn query_surrogate<T>(
        &mut self,
        query: impl FnOnce(&Self, &mut (dyn Surrogate + Send + Sync)) -> Result<T, ENNError>,
    ) -> Result<T, ENNError> {
        let mut surrogate = self
            .surrogate
            .take()
            .ok_or_else(|| ENNError::InvalidParameter("No surrogate".to_string()))?;
        let result = query(self, surrogate.as_mut());
        self.surrogate = Some(surrogate);
        result
    }

    pub fn posterior_mu(&mut self, x_natural: &ArrayView2<f64>) -> Result<Array2<f64>, ENNError> {
        if x_natural.ncols() != self.num_dim {
            return Err(ENNError::InvalidShape {
                expected: vec![x_natural.nrows(), self.num_dim],
                got: vec![x_natural.nrows(), x_natural.ncols()],
            });
        }
        if let Some(seconds) = self.refresh_fit()? {
            self.telemetry.dt_tune += seconds;
            self.write_snapshot(false)?;
        }
        let x_unit = crate::candidates::to_unit(x_natural, &self.bounds.view());
        self.query_surrogate(|_, surrogate| {
            crate::distribution::as_matrix(surrogate.predict(&x_unit.view())?.mean())
        })
    }
}
