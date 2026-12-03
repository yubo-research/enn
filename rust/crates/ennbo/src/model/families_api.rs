use ndarray::{Array1, Array2};

use super::EpistemicNearestNeighbors;
use crate::backend::{EnnBackend, TrainRowsAtResult};
use crate::error::ENNError;
use crate::layout::EnnLayout;
use crate::likelihood::{resolve_families, Likelihood};
use crate::metric_auto::MetricLearning;
use crate::store_identity::{claim_store_dir, StoreIdentity};

impl EpistemicNearestNeighbors {
    pub fn new_empty_with_families(
        num_dim: usize,
        num_metrics: usize,
        layout: EnnLayout,
        pending_flush_threshold: Option<usize>,
        families: Option<Vec<Likelihood>>,
    ) -> Result<Self, ENNError> {
        let work_dir = layout.work_dir();
        claim_store_dir(work_dir)?;
        let families = resolve_families(families, num_metrics)?;
        let identity = StoreIdentity::of(&layout, (num_dim, num_metrics), &[], &families);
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
            families,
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

    pub fn train_rows_at(&self, indices: &[usize]) -> Result<TrainRowsAtResult, ENNError> {
        self.rows().train_rows_at(indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn new_empty_with_families_stores_and_exposes_families() {
        let fams = vec![Likelihood::censored(0.0, 1.0).unwrap(), Likelihood::Poisson];
        let dir = tempfile::tempdir().unwrap();
        let mut model = EpistemicNearestNeighbors::new_empty_with_families(
            1,
            2,
            EnnLayout::new(dir.path(), false).unwrap(),
            None,
            Some(fams.clone()),
        )
        .unwrap();
        assert_eq!(model.families(), fams.as_slice());
        assert_eq!(model.len(), 0);
        let prior = |m: &EpistemicNearestNeighbors| {
            crate::posterior::Prior::of_model(m, &crate::ENNParams::new(1, 1.0, 1.0).unwrap())
        };
        assert_eq!(prior(&model).latent_mean(&fams[1], 1), 0.0);
        assert!(model
            .add(&array![[0.5]].view(), &array![[0.5, 2.5]].view(), None)
            .is_err());
        model
            .add(
                &array![[0.5], [0.7]].view(),
                &array![[0.5, 2.0], [1.0, 6.0]].view(),
                None,
            )
            .unwrap();
        assert_eq!(
            model.y_scale()[1],
            1.0,
            "count metrics are not standardized"
        );
        assert!((model.y_scale()[0] - 0.25).abs() < 1e-12);
        assert!((prior(&model).latent_mean(&fams[1], 1) - 4f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn rows_on_censored_bounds_are_stored_as_given_and_yvar_is_rejected_for_counts() {
        let train_x = array![[0.0], [1.0], [0.5]];
        let train_y = array![[0.0], [1.0], [0.25]];
        let dir = tempfile::tempdir().unwrap();
        let model = EpistemicNearestNeighbors::new_with_storage(
            train_x.clone(),
            train_y.clone(),
            None,
            EnnLayout::new(dir.path(), false).unwrap(),
            Some(vec![Likelihood::censored(0.0, 1.0).unwrap()]),
        )
        .unwrap();
        let (_, y, _) = model.train_rows_at(&[0, 1, 2]).unwrap();
        assert_eq!(y, train_y);
        let dir2 = tempfile::tempdir().unwrap();
        let err = EpistemicNearestNeighbors::new_with_storage(
            train_x,
            array![[0.0], [1.0], [1.0]],
            Some(array![[0.1], [0.1], [0.1]]),
            EnnLayout::new(dir2.path(), false).unwrap(),
            Some(vec![Likelihood::bernoulli()]),
        );
        assert!(err.is_err());
    }
}
