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
            self.set_metric_scale_deferring_rebuild(Array1::from(update.x_scale))?;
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
            metric.restore_scale(&scale.to_vec(), state.as_ref());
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
        if self.num_dim > crate::metric_auto::DISK_RESERVOIR_ABOVE_NUM_DIM {
            metric.attach_disk_reservoir(self.layout.work_dir())?;
        }
        self.auto_metric = Some(metric);
        self.observe_auto_metric(x, y)
    }

    pub(super) fn index_rows_after_metric(
        &mut self,
        tied: Vec<Vec<usize>>,
        rows: super::ModelRows,
    ) -> Result<(), ENNError> {
        self.enable_auto_metric(tied, &rows.train_x.view(), &rows.train_y.view())?;
        let yvar = rows.train_yvar.as_ref().map(|v| v.view());
        self.backend
            .append_rows(&rows.train_x.view(), &rows.train_y.view(), yvar.as_ref())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::EnnLayout;
    use ndarray::Array2;

    fn uniform_rows(n: usize, d: usize, seed: u64) -> Array2<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        Array2::from_shape_fn((n, d), |_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        })
    }

    fn recall_under_learned_metric(model: &EpistemicNearestNeighbors, x: &Array2<f64>) -> f64 {
        let scale = model.metric_scale().expect("a learned metric");
        let ratio = scale.iter().copied().fold(0.0, f64::max) / scale.iter().copied().fold(f64::MAX, f64::min);
        assert!(ratio > 100.0, "precondition: anisotropic learned scale, ratio {ratio}");
        let q = uniform_rows(100, x.ncols(), 99);
        let got = model.neighbors(&q.view(), 5, false).unwrap();
        let inv: Vec<f64> = scale.iter().map(|s| 1.0 / s).collect();
        let mut hits = 0;
        for (r, qr) in q.rows().into_iter().enumerate() {
            let mut d: Vec<(f64, i64)> = x
                .rows()
                .into_iter()
                .enumerate()
                .map(|(i, xr)| {
                    let s: f64 = xr.iter().zip(qr.iter()).zip(&inv).map(|((a, b), w)| ((b - a) * w).powi(2)).sum();
                    (s, i as i64)
                })
                .collect();
            d.select_nth_unstable_by(4, |u, v| u.0.total_cmp(&v.0));
            hits += d[..5].iter().filter(|t| got.row(r).iter().any(|&g| g == t.1)).count();
        }
        hits as f64 / (5 * q.nrows()) as f64
    }

    fn anisotropic_rows() -> (Array2<f64>, Array2<f64>) {
        let x = uniform_rows(10_000, 8, 7);
        let y = x.column(0).mapv(|v| (6.0 * v).sin()).insert_axis(ndarray::Axis(1));
        (x, y)
    }

    #[test]
    fn rows_given_to_the_constructor_are_indexed_under_the_learned_metric() {
        let dir = tempfile::tempdir().unwrap();
        let (x, y) = anisotropic_rows();
        let layout = EnnLayout::new(dir.path().join("s"), true).unwrap();
        let model = EpistemicNearestNeighbors::new(x.clone(), y, None, layout).unwrap();
        let recall = recall_under_learned_metric(&model, &x);
        assert!(recall > 0.8, "recall@5 {recall}");
    }

    #[test]
    fn one_large_add_is_indexed_under_the_metric_it_teaches() {
        let dir = tempfile::tempdir().unwrap();
        let (x, y) = anisotropic_rows();
        let layout = EnnLayout::new(dir.path().join("s"), true).unwrap();
        let mut model =
            EpistemicNearestNeighbors::new(Array2::zeros((0, 8)), Array2::zeros((0, 1)), None, layout).unwrap();
        model.add(&x.view(), &y.view(), None).unwrap();
        let recall = recall_under_learned_metric(&model, &x);
        assert!(recall > 0.8, "recall@5 {recall}");
    }
    #[test]
    fn weights_set_with_no_later_adds_reach_the_index() {
        let dir = tempfile::tempdir().unwrap();
        let x = uniform_rows(10_000, 8, 8);
        let y = x.column(0).mapv(|v| (6.0 * v).sin()).insert_axis(ndarray::Axis(1));
        let layout = EnnLayout::new(dir.path().join("s"), true).unwrap();
        let mut model = EpistemicNearestNeighbors::new(x.clone(), y, None, layout).unwrap();
        model.metric_set_weights(&[1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1.0, 1.0]).unwrap();
        let recall = recall_under_learned_metric(&model, &x);
        assert!(recall > 0.8, "recall@5 {recall}");
    }

    fn largest_leaves_file(index_dir: &std::path::Path) -> (String, u64) {
        std::fs::read_dir(index_dir)
            .unwrap()
            .map(|e| e.unwrap())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".leaves"))
            .map(|e| (e.file_name().to_string_lossy().into_owned(), e.metadata().unwrap().len()))
            .max_by_key(|(_, len)| *len)
            .expect("precondition: a run on disk")
    }

    #[test]
    fn a_learned_metric_change_does_not_rewrite_the_largest_run() {
        let dir = tempfile::tempdir().unwrap();
        let work = dir.path().join("s");
        let sine_of_dim_0 = |x: &Array2<f64>| x.column(0).mapv(|v| (6.0 * v).sin()).insert_axis(ndarray::Axis(1));
        let x = uniform_rows(40_000, 4, 9);
        let mut model = EpistemicNearestNeighbors::new_empty(4, 1, EnnLayout::new(&work, true).unwrap()).unwrap();
        model.metric_configure(None, None, Some(1_000)).unwrap();
        model.add(&x.view(), &sine_of_dim_0(&x).view(), None).unwrap();
        model.metric_set_weights(&[1e-4, 1.0, 1e2, 1.0]).unwrap();
        model.persist_index_to_disk().unwrap();
        let (before, rows_bytes) = largest_leaves_file(&work.join("index"));
        let scale_before = model.metric_scale().unwrap().to_vec();
        let refits_before = model.metric_snapshot().unwrap().counters.num_refits;
        model.metric_configure(Some(1.001), None, None).unwrap();
        let x_new = uniform_rows(100, 4, 10);
        model.add(&x_new.view(), &sine_of_dim_0(&x_new).view(), None).unwrap();
        let scale_after = model.metric_scale().unwrap().to_vec();
        let moved = scale_before.iter().zip(&scale_after).map(|(a, b)| (a / b).ln().abs()).fold(0.0, f64::max);
        let refits_after = model.metric_snapshot().unwrap().counters.num_refits;
        assert!(refits_after > refits_before, "precondition: the add triggers a refit");
        assert!(moved > 1.0, "precondition: the refit moves the scale, {scale_before:?} -> {scale_after:?}");
        model.persist_index_to_disk().unwrap();
        assert!(
            work.join("index").join(&before).exists(),
            "an automatic refit rewrote the largest run ({before}, {rows_bytes} bytes) during an add of 100 rows; \
             learned metric changes must defer the rebuild to later adds"
        );
    }
}
