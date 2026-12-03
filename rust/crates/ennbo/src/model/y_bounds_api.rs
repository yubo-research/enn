use ndarray::{Array1, Array2};

use super::EpistemicNearestNeighbors;
use crate::backend::{EnnBackend, TrainRowsAtResult};
use crate::error::ENNError;
use crate::layout::EnnLayout;
use crate::metric_auto::MetricLearning;
use crate::store_identity::{claim_store_dir, StoreIdentity};
use crate::y_bounds::resolve_y_bounds;

impl EpistemicNearestNeighbors {
    pub fn new_empty_with_y_bounds(
        num_dim: usize,
        num_metrics: usize,
        layout: EnnLayout,
        pending_flush_threshold: Option<usize>,
        y_bounds: Option<Array2<f64>>,
    ) -> Result<Self, ENNError> {
        let work_dir = layout.work_dir();
        claim_store_dir(work_dir)?;
        let y_bounds = resolve_y_bounds(y_bounds.as_ref(), num_metrics)?;
        let identity = StoreIdentity::of(&layout, (num_dim, num_metrics), &[], &y_bounds);
        identity.record(work_dir)?;
        let backend = EnnBackend::new_empty_disk(
            work_dir.to_path_buf(),
            num_dim,
            num_metrics,
            pending_flush_threshold,
        )?;
        let auto = layout.metric_learning() == MetricLearning::Auto;
        let mut model = Self {
            layout,
            backend,
            num_obs: 0,
            num_dim,
            num_metrics,
            scale_x: false,
            x_scale: Array1::ones(num_dim),
            y_scale: Array1::ones(num_metrics),
            y_bounds,
            y_sum: Array1::zeros(num_metrics),
            y_sumsq: Array1::zeros(num_metrics),
            auto_metric: None,
            tied_groups: Vec::new(),
        };
        if auto {
            model.enable_auto_metric(
                Vec::new(),
                &Array2::zeros((0, num_dim)).view(),
                &Array2::zeros((0, num_metrics)).view(),
            )?;
        }
        identity.commit(model.layout.work_dir())?;
        Ok(model)
    }

    pub fn y_bounds(&self) -> &Array2<f64> {
        &self.y_bounds
    }

    pub fn train_rows_at(&self, indices: &[usize]) -> Result<TrainRowsAtResult, ENNError> {
        self.rows().train_rows_at(indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn new_empty_with_y_bounds_stores_and_exposes_bounds() {
        let bounds = array![[0.0, 1.0]];
        let dir = tempfile::tempdir().unwrap();
        let model = EpistemicNearestNeighbors::new_empty_with_y_bounds(
            1,
            1,
            crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
            None,
            Some(bounds.clone()),
        )
        .unwrap();
        assert!(crate::y_bounds::bounds_match(model.y_bounds(), &bounds));
        assert_eq!(model.len(), 0);
    }

    #[test]
    fn rows_on_the_bounds_are_stored_as_given() {
        let train_x = array![[0.0], [1.0], [0.5]];
        let train_y = array![[0.0], [1.0], [0.25]];
        let bounds = array![[0.0, 1.0]];
        let dir = tempfile::tempdir().unwrap();
        let model = EpistemicNearestNeighbors::new_with_storage(
            train_x,
            train_y.clone(),
            None,
            crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
            Some(bounds),
        )
        .unwrap();
        let (_, y, _) = model.train_rows_at(&[0, 1, 2]).unwrap();
        assert_eq!(y, train_y);
        assert_eq!(model.rows().row_y(1).unwrap()[0], 1.0);
    }
}
