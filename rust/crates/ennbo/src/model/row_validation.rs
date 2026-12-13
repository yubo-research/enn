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
    ) -> Result<(), ENNError> {
        ennbo_bpann::observation::bpann_check_append(self.backend.append_layout()?, x, y, yvar)?;
        validate_finite_xy(x, y, yvar)
    }

    pub(crate) fn prepare_new_rows(
        &self,
        train_x: &ArrayView2<f64>,
        train_y: &ArrayView2<f64>,
        train_yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        self.validate_add(train_x, train_y, train_yvar)?;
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
