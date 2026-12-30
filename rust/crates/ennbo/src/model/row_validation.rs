use ennbo_bpann::{NewRows, RowOutputs};
use ndarray::ArrayView2;

use super::EpistemicNearestNeighbors;
use crate::backend::StoredOutputs;
use crate::error::ENNError;
use crate::likelihood::{check_count_yvar, check_pooled_rows, check_rows, resolve_families, Likelihood};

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
        check_count_yvar(&families, train_yvar)?;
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
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        let outputs = RowOutputs {
            y: *y,
            yvar: yvar.copied(),
            num_trials: None,
        };
        self.check_new_rows(x, &outputs)
    }

    pub(super) fn check_new_rows(&self, x: &ArrayView2<f64>, outputs: &RowOutputs) -> Result<(), ENNError> {
        self.validate_add(x, &outputs.y, outputs.yvar.as_ref())?;
        outputs.check_trials()?;
        self.check_outputs(outputs, outputs.num_trials)?;
        self.require_memory_for(NewRows::of(x.nrows(), outputs), false)
    }

    pub(super) fn check_replacement(&self, rows: &[usize], outputs: &RowOutputs) -> Result<(), ENNError> {
        StoredOutputs(&self.backend).check_replacement(rows, outputs)?;
        let no_x = ndarray::Array2::zeros((rows.len(), 0));
        validate_finite_xy(&no_x.view(), &outputs.y, outputs.yvar.as_ref())?;
        let kept = match outputs.num_trials {
            Some(_) => None,
            None => StoredOutputs(&self.backend).trials_unless_all_one(rows.iter().copied())?,
        };
        self.check_outputs(outputs, outputs.num_trials.or(kept.as_deref()))?;
        self.require_memory_for(NewRows::of(0, outputs), !rows.is_empty())
    }

    fn check_outputs(&self, outputs: &RowOutputs, num_trials: Option<&[u64]>) -> Result<(), ENNError> {
        let counts = self.families.iter().any(|f| !f.is_closed_form());
        if !counts && num_trials.is_some_and(|t| t.iter().any(|&n| n > 1)) {
            return Err(ENNError::InvalidParameter(
                "num_trials > 1 needs a count metric; for other metrics give the mean of the trials \
                 as y and its variance as yvar"
                    .into(),
            ));
        }
        check_count_yvar(&self.families, outputs.yvar.as_ref())?;
        check_pooled_rows(&self.families, outputs.y, num_trials)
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
