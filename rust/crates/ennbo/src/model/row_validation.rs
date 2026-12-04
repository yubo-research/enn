use ndarray::ArrayView2;

use super::EpistemicNearestNeighbors;
use crate::error::ENNError;
use crate::likelihood::{check_rows, resolve_families, Likelihood};

impl EpistemicNearestNeighbors {
    pub(super) fn validate_shapes(
        train_x: &ArrayView2<f64>,
        train_y: &ArrayView2<f64>,
        train_yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        if train_x.nrows() != train_y.nrows() {
            return Err(ENNError::InvalidShape {
                expected: vec![train_y.nrows(), train_x.ncols()],
                got: vec![train_x.nrows(), train_x.ncols()],
            });
        }
        if let Some(yvar) = train_yvar {
            if yvar.shape() != train_y.shape() {
                return Err(ENNError::InvalidShape {
                    expected: train_y.shape().to_vec(),
                    got: yvar.shape().to_vec(),
                });
            }
        }
        validate_finite_xy(train_x, train_y, train_yvar)
    }

    pub(crate) fn validate_first_rows(
        train_x: &ArrayView2<f64>,
        train_y: &ArrayView2<f64>,
        train_yvar: Option<&ArrayView2<f64>>,
        families: Option<&[Likelihood]>,
    ) -> Result<(), ENNError> {
        Self::validate_shapes(train_x, train_y, train_yvar)?;
        let families = resolve_families(families.map(<[Likelihood]>::to_vec), train_y.ncols())?;
        super::reject_yvar_for_counts(&families, train_yvar.is_some())?;
        check_rows(&families, *train_y)
    }

    fn validate_add(
        &self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Option<ENNError> {
        if x.nrows() != y.nrows() || x.ncols() != self.num_dim || y.ncols() != self.num_metrics {
            return Some(ENNError::InvalidShape {
                expected: vec![y.nrows(), self.num_metrics],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if y.ncols() != self.num_metrics {
            return Some(ENNError::InvalidParameter(format!(
                "y has {} metric columns but model expects {}",
                y.ncols(),
                self.num_metrics
            )));
        }
        if let Err(e) = validate_finite_xy(x, y, yvar) {
            return Some(e);
        }
        match (yvar, self.rows().row_yvar(0).ok().flatten().is_some()) {
            (Some(yv), _) if yv.shape() != y.shape() => Some(ENNError::InvalidShape {
                expected: y.shape().to_vec(),
                got: yv.shape().to_vec(),
            }),
            (Some(_), false) if self.num_obs > 0 => Some(ENNError::InvalidParameter(
                "yvar provided but model has no existing yvar".to_string(),
            )),
            (None, true) if self.num_obs > 0 => Some(ENNError::InvalidParameter(
                "yvar must be provided if model has existing yvar".to_string(),
            )),
            _ => None,
        }
    }

    pub(crate) fn prepare_new_rows(
        &self,
        train_x: &ArrayView2<f64>,
        train_y: &ArrayView2<f64>,
        train_yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        if let Some(err) = self.validate_add(train_x, train_y, train_yvar) {
            return Err(err);
        }
        check_rows(&self.families, *train_y)
    }
}

fn validate_finite_xy(
    x: &ArrayView2<f64>,
    y: &ArrayView2<f64>,
    yvar: Option<&ArrayView2<f64>>,
) -> Result<(), ENNError> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(ENNError::InvalidParameter(
            "x must contain only finite values".to_string(),
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(ENNError::InvalidParameter(
            "y must contain only finite values".to_string(),
        ));
    }
    if let Some(yv) = yvar {
        if yv.iter().any(|v| !v.is_finite()) {
            return Err(ENNError::InvalidParameter(
                "yvar must contain only finite values".to_string(),
            ));
        }
        if yv.iter().any(|&v| v < 0.0) {
            return Err(ENNError::InvalidParameter(
                "yvar must be non-negative".to_string(),
            ));
        }
    }
    Ok(())
}
