use ndarray::{Array1, ArrayView2};

use super::EpistemicNearestNeighbors;
use crate::error::ENNError;
use crate::metric_auto::{AutoMetric, AutoMetricState, MetricSnapshot};
use crate::metric_weights::validate_tied_dims;

impl EpistemicNearestNeighbors {
    pub(crate) fn observe_auto_metric(
        &mut self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<(), ENNError> {
        let Some(metric) = self.auto_metric.as_mut() else {
            return Ok(());
        };
        let refits_before = metric.num_refits();
        let x_flat: Vec<f64> = x.iter().copied().collect();
        let y_flat: Vec<f64> = y.iter().copied().collect();
        let update = metric.observe(&x_flat, &y_flat, x.nrows())?;
        let refitted = metric.num_refits() != refits_before;
        if let Some(update) = update {
            self.set_metric_scale(Array1::from(update.x_scale))?;
        }
        if refitted {
            self.save_auto_metric_state()?;
        }
        match self.auto_metric.as_mut() {
            Some(metric) => metric.save_reservoir_if_due(self.layout.work_dir()),
            None => Ok(()),
        }
    }

    fn save_auto_metric_state(&self) -> Result<(), ENNError> {
        match &self.auto_metric {
            Some(metric) => metric.save_state(self.layout.work_dir()),
            None => Ok(()),
        }
    }

    fn stored_rows(
        &self,
        indices: &[usize],
        scattered: bool,
    ) -> Result<(Vec<f64>, Vec<f64>), ENNError> {
        let (x, y) = match scattered {
            true => self.backend.scattered_rows(indices)?,
            false => self
                .backend
                .train_rows_at(indices)
                .map(|(x, y, _)| (x, y))?,
        };
        let y = match &self.original_y {
            Some(history) => history.gather(indices)?,
            None => y,
        };
        Ok((x.iter().copied().collect(), y.iter().copied().collect()))
    }

    fn replay_stored_rows(&self, metric: &mut AutoMetric) -> Result<(), ENNError> {
        let mut from = 0;
        if let Some(state) = metric.saved_reservoir(self.layout.work_dir(), self.num_obs) {
            let (x, y) = match metric.saved_reservoir_rows(self.layout.work_dir(), &state) {
                Some(rows) => rows,
                None => self.stored_rows(&state.slots, true)?,
            };
            metric.restore_reservoir(&state, &x, &y)?;
            from = state.num_seen;
        }
        let chunk = super::stats_chunk_rows(self.num_dim);
        for start in (from..self.num_obs).step_by(chunk) {
            let end = (start + chunk).min(self.num_obs);
            let indices: Vec<usize> = (start..end).collect();
            let (x, y) = self.stored_rows(&indices, false)?;
            metric.replay_rows(&x, &y, indices.len())?;
        }
        match from {
            0 if self.num_obs > 0 => metric.save_reservoir(self.layout.work_dir()),
            _ => metric.save_reservoir_if_due(self.layout.work_dir()),
        }
    }

    pub(crate) fn restore_auto_metric(&mut self) -> Result<(), ENNError> {
        let Some(mut metric) = self.auto_metric.take() else {
            return Ok(());
        };
        let state = AutoMetricState::load(self.layout.work_dir())?;
        if let Some(state) = &state {
            metric.apply_policy(state)?;
        }
        self.replay_stored_rows(&mut metric)?;
        if let Some(scale) = self.metric_scale() {
            metric.restore_scale(&scale.to_vec());
        }
        if let Some(state) = state {
            metric.restore_progress(state);
        }
        self.auto_metric = Some(metric);
        Ok(())
    }

    pub fn enable_auto_metric(
        &mut self,
        tied: Vec<Vec<usize>>,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
    ) -> Result<(), ENNError> {
        if !self.layout.weighting() {
            return Err(ENNError::InvalidParameter(
                "enable_auto_metric requires weighting".into(),
            ));
        }
        validate_tied_dims(&tied, self.num_dim)?;
        let mut metric = AutoMetric::new(self.num_dim, self.num_metrics, tied, 0)?;
        if self.num_dim > 256 {
            metric.attach_disk_reservoir(self.layout.work_dir())?;
        }
        self.auto_metric = Some(metric);
        self.observe_auto_metric(x, y)
    }

    pub fn metric_snapshot(&self) -> Option<MetricSnapshot> {
        self.auto_metric.as_ref().map(|m| m.snapshot())
    }

    pub fn metric_tied(&self) -> Option<&[Vec<usize>]> {
        self.auto_metric.as_ref().map(|m| m.tied())
    }

    pub fn metric_weights(&self) -> Option<&[f64]> {
        self.auto_metric.as_ref().map(|m| m.weights())
    }

    pub fn metric_configure(
        &mut self,
        refit_growth: Option<f64>,
        seed: Option<u64>,
        capacity: Option<usize>,
    ) -> Result<(), ENNError> {
        let metric = self.auto_metric.as_mut().ok_or_else(|| {
            ENNError::InvalidParameter("metric policy requires metric_learning=AUTO".into())
        })?;
        metric.configure(refit_growth, seed, capacity)?;
        if refit_growth.is_some() || seed.is_some() || capacity.is_some() {
            self.save_auto_metric_state()?;
        }
        Ok(())
    }

    pub fn metric_set_weights(&mut self, weights: &[f64]) -> Result<(), ENNError> {
        let update = {
            let metric = self.auto_metric.as_mut().ok_or_else(|| {
                ENNError::InvalidParameter("set_weights requires metric_learning=AUTO".into())
            })?;
            metric.set_weights(weights)?
        };
        self.set_metric_scale(Array1::from(update.x_scale))?;
        self.save_auto_metric_state()
    }
}
