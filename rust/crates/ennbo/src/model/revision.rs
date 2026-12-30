use ennbo_bpann::{NewRows, RowOutputs};
use ndarray::{Array2, ArrayView2};

use super::{stats_chunk_rows, sync_obs_stats_from_backend, EpistemicNearestNeighbors, YMoments};
use crate::backend::{StoreMemory, StoredOutputs};
use crate::error::ENNError;
use crate::likelihood::Likelihood;
use crate::store_identity::StoreIdentity;

impl EpistemicNearestNeighbors {
    pub fn add_rows(&mut self, x: &ArrayView2<f64>, outputs: &RowOutputs) -> Result<(), ENNError> {
        self.check_new_rows(x, outputs)?;
        if x.nrows() == 0 {
            return Ok(());
        }
        StoreMemory(&self.backend).reserve_for(NewRows::of(x.nrows(), outputs))?;
        let extra: u64 = outputs.num_trials.map_or(0, |t| t.iter().map(|n| n - 1).sum());
        if extra > 0 {
            self.mark_revised()?;
        }
        match outcomes_per_trial(&self.families, &outputs.y, outputs.num_trials) {
            Some(y) => self.observe_auto_metric(x, &y.view())?,
            None => self.observe_auto_metric(x, &outputs.y)?,
        }
        StoredOutputs(&self.backend).append(x, outputs)?;
        self.y_moments.accumulate(outputs.y);
        self.y_moments.set_extra_trials(self.y_moments.extra_trials() + extra);
        self.num_obs = self.backend.len();
        self.refresh_y_scale();
        if self.num_obs >= self.moments_saved_obs + stats_chunk_rows(self.num_metrics) {
            self.save_moments()?;
        }
        Ok(())
    }

    pub fn replace_rows(&mut self, rows: &[usize], outputs: &RowOutputs) -> Result<(), ENNError> {
        self.check_replacement(rows, outputs)?;
        if rows.is_empty() {
            return Ok(());
        }
        let mut old_y = Array2::zeros(outputs.y.dim());
        for (mut dst, &row) in old_y.rows_mut().into_iter().zip(rows) {
            dst.assign(&self.backend.row_y(row)?);
        }
        let trials_in = |model: &Self| StoredOutputs(&model.backend).trials_unless_all_one(rows.iter().copied());
        let sum = |t: &Option<Vec<u64>>| t.as_ref().map_or(rows.len() as u64, |t| t.iter().sum());
        let old_trials = sum(&trials_in(self)?);
        self.mark_revised()?;
        self.changes.note_replacement();
        self.layout.on_disk(YMoments::forget_saved)?;
        if let Some(metric) = self.auto_metric.as_mut() {
            metric.reread_sample_from_store();
        }
        if let Err(e) = StoredOutputs(&self.backend).replace(rows, outputs) {
            sync_obs_stats_from_backend(self)?;
            return Err(e);
        }
        let new_trials = trials_in(self)?;
        self.y_moments.replace(old_y.view(), outputs.y);
        let kept = self.y_moments.extra_trials() + rows.len() as u64 - old_trials;
        self.y_moments
            .set_extra_trials(kept + sum(&new_trials) - rows.len() as u64);
        self.refresh_y_scale();
        self.save_moments()?;
        self.refit_auto_metric_if_due()
    }

    fn mark_revised(&self) -> Result<(), ENNError> {
        if StoredOutputs(&self.backend).has_revised_rows()? {
            return Ok(());
        }
        self.layout.on_disk(StoreIdentity::mark_revised)
    }

    pub(crate) fn require_single_trials(&self, what: &str) -> Result<(), ENNError> {
        if self.y_moments.extra_trials() == 0 {
            return Ok(());
        }
        Err(ENNError::InvalidParameter(format!(
            "{what} does not support stores with rows of more than one trial"
        )))
    }
}

pub(super) fn outcomes_per_trial(
    families: &[Likelihood],
    y: &ArrayView2<f64>,
    num_trials: Option<&[u64]>,
) -> Option<Array2<f64>> {
    let trials = num_trials.filter(|t| t.iter().any(|&n| n > 1))?;
    let mut out = y.to_owned();
    for (mut row, &n) in out.rows_mut().into_iter().zip(trials) {
        for (v, _) in row.iter_mut().zip(families).filter(|(_, f)| !f.is_closed_form()) {
            *v /= n as f64;
        }
    }
    Some(out)
}

#[cfg(test)]
#[path = "tests_replace.rs"]
mod tests_replace;

#[cfg(test)]
#[path = "tests_trials.rs"]
mod tests_trials;
