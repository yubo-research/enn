use ennbo_bpann::{BpannError, RowOutputs};
use ndarray::ArrayView2;

use super::EnnBackend;
use crate::error::ENNError;

pub(crate) struct StoredOutputs<'a>(pub(crate) &'a EnnBackend);

impl StoredOutputs<'_> {
    pub(crate) fn append(&self, x: &ArrayView2<f64>, outputs: &RowOutputs) -> Result<(), ENNError> {
        Ok(self.0.write()?.append_outputs(x, outputs)?)
    }

    pub(crate) fn replace(&self, rows: &[usize], outputs: &RowOutputs) -> Result<(), ENNError> {
        Ok(self.0.write()?.replace_rows(rows, outputs)?)
    }

    pub(crate) fn check_replacement(&self, rows: &[usize], outputs: &RowOutputs) -> Result<(), ENNError> {
        Ok(self.0.read()?.check_replacement(rows, outputs)?)
    }

    pub(crate) fn has_revised_rows(&self) -> Result<bool, ENNError> {
        Ok(self.0.read()?.has_revised_rows())
    }

    pub(crate) fn trials_unless_all_one(
        &self,
        mut rows: impl Iterator<Item = usize>,
    ) -> Result<Option<Vec<u64>>, ENNError> {
        let g = self.0.read()?;
        Ok(rows.try_fold(Some(Vec::new()), |all, i| {
            let trials = g.row_trials(i)?;
            Ok::<_, BpannError>(all.zip(trials).map(|(mut all, n)| {
                all.push(n);
                all
            }))
        })?)
    }

    pub(crate) fn extra_trials(&self, rows: std::ops::Range<usize>) -> Result<u64, ENNError> {
        let trials = self.trials_unless_all_one(rows)?;
        Ok(trials.map_or(0, |t| t.iter().map(|n| n - 1).sum()))
    }
}
