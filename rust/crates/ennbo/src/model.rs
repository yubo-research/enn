use ndarray::{Array1, Array2, ArrayView2};
use std::path::PathBuf;

use crate::backend::EnnBackend;
use crate::error::ENNError;
use crate::layout::EnnLayout;
use crate::likelihood::{check_rows, resolve_families, Likelihood};
use crate::metric_auto::AutoMetric;
use crate::posterior::{candidates_from_search, neighbor_search_k, select_neighbors};
use crate::store_identity::{claim_store_dir, StoreIdentity};

const STATS_CHUNK_BYTES: usize = 1 << 20;

pub(crate) fn stats_chunk_rows(row_width: usize) -> usize {
    (STATS_CHUNK_BYTES / (8 * row_width.max(1))).max(1)
}

mod access;
mod auto_api;
mod families_api;
mod metric;
mod outputs_api;
mod row_validation;
mod y_moments;
pub use access::{EnnIndexAccess, EnnRowAccess};
pub(crate) use y_moments::{y_scale, YMoments};

struct ModelRows {
    train_x: Array2<f64>,
    train_y: Array2<f64>,
    train_yvar: Option<Array2<f64>>,
}

pub struct EpistemicNearestNeighbors {
    pub(crate) layout: EnnLayout,
    pub(crate) backend: EnnBackend,
    pub(crate) num_obs: usize,
    pub(crate) num_dim: usize,
    pub(crate) num_metrics: usize,
    pub(crate) y_scale: Array1<f64>,
    pub(crate) families: Vec<Likelihood>,
    y_moments: YMoments,
    moments_saved_obs: usize,
    pub(crate) auto_metric: Option<AutoMetric>,
    tied_groups: Vec<Vec<usize>>,
}

impl EpistemicNearestNeighbors {
    pub fn new(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        layout: EnnLayout,
    ) -> Result<Self, ENNError> {
        Self::new_with_storage(train_x, train_y, train_yvar, layout, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_storage(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        layout: EnnLayout,
        families: Option<Vec<Likelihood>>,
    ) -> Result<Self, ENNError> {
        Self::new_configured(train_x, train_y, train_yvar, layout, families, Vec::new())
    }

    pub fn new_configured(
        train_x: Array2<f64>,
        train_y: Array2<f64>,
        train_yvar: Option<Array2<f64>>,
        layout: EnnLayout,
        families: Option<Vec<Likelihood>>,
        tied_dims: Vec<Vec<usize>>,
    ) -> Result<Self, ENNError> {
        layout.validate()?;
        crate::metric_weights::require_weighting_for_ties(&tied_dims, layout.weighting())?;
        crate::metric_weights::validate_tied_dims(&tied_dims, train_x.ncols())?;
        let yvar_view = train_yvar.as_ref().map(|v| v.view());
        Self::validate_shapes(&train_x.view(), &train_y.view(), yvar_view.as_ref())?;
        claim_store_dir(layout.work_dir())?;
        Self::assemble(
            ModelRows {
                train_x,
                train_y,
                train_yvar,
            },
            layout,
            families,
            tied_dims,
            false,
        )
    }

    pub fn open(work_dir: impl Into<PathBuf>) -> Result<Self, ENNError> {
        let work_dir = work_dir.into();
        let identity = StoreIdentity::load(&work_dir)?;
        let layout = identity.layout(work_dir)?;
        Self::assemble(
            ModelRows {
                train_x: Array2::zeros((0, identity.num_dim)),
                train_y: Array2::zeros((0, identity.num_metrics)),
                train_yvar: None,
            },
            layout,
            Some(identity.families.clone()),
            identity.tied_dims,
            true,
        )
    }

    fn assemble(
        rows: ModelRows,
        layout: EnnLayout,
        families: Option<Vec<Likelihood>>,
        tied_dims: Vec<Vec<usize>>,
        reopen: bool,
    ) -> Result<Self, ENNError> {
        let ModelRows {
            train_x,
            train_y,
            train_yvar,
        } = rows;
        let auto = layout.metric_learning() == crate::metric_auto::MetricLearning::Auto;
        let index_after_metric = auto && !reopen && train_x.nrows() > 0;
        let auto_rows = (auto && !index_after_metric).then(|| (train_x.clone(), train_y.clone()));
        let num_dim = train_x.ncols();
        let num_metrics = train_y.ncols();
        let work_dir = layout.work_dir();
        let families = resolve_families(families, num_metrics)?;

        if !reopen {
            check_rows(&families, train_y.view())?;
            reject_yvar_for_counts(&families, train_yvar.is_some())?;
        }

        let num_obs = train_x.nrows();
        let y_moments = YMoments::of_rows(train_y.view());
        let y_scale = y_moments.scale(&families);
        let identity = StoreIdentity::of(&layout, (num_dim, num_metrics), &tied_dims, &families);
        if !reopen {
            identity.record(work_dir)?;
        }
        let requested_store = (!reopen).then(|| layout.backing_store());
        let (backend, unindexed) = match index_after_metric {
            true => (
                EnnBackend::new_disk(
                    work_dir.to_path_buf(),
                    (
                        Array2::zeros((0, num_dim)),
                        Array2::zeros((0, num_metrics)),
                        None,
                    ),
                    requested_store,
                )?,
                Some(ModelRows {
                    train_x,
                    train_y,
                    train_yvar,
                }),
            ),
            false => (
                EnnBackend::new_disk(
                    work_dir.to_path_buf(),
                    (train_x, train_y, train_yvar),
                    requested_store,
                )?,
                None,
            ),
        };

        let layout = layout.with_backing_store(crate::backend::backend_index_kind(&backend)?);
        let mut model = Self {
            layout,
            backend,
            num_obs,
            num_dim,
            num_metrics,
            y_scale,
            families,
            y_moments,
            moments_saved_obs: 0,
            auto_metric: None,
            tied_groups: Vec::new(),
        };
        if let Some(rows) = unindexed {
            model.index_rows_after_metric(tied_dims.clone(), rows)?;
        }
        if reopen || model.num_obs != model.backend.len() {
            sync_obs_stats_from_backend(&mut model)?;
        }
        model.save_moments()?;
        model.set_tied_groups(tied_dims.clone())?;
        if let Some((x, y)) = auto_rows {
            model.enable_auto_metric(tied_dims, &x.view(), &y.view())?;
            if reopen {
                model.restore_auto_metric()?;
            }
        }
        if !reopen {
            identity.commit(model.layout.work_dir())?;
        }
        Ok(model)
    }

    pub fn new_empty(
        num_dim: usize,
        num_metrics: usize,
        layout: EnnLayout,
    ) -> Result<Self, ENNError> {
        Self::new_empty_with_families(num_dim, num_metrics, layout, None)
    }

    pub fn add(
        &mut self,
        train_x: &ArrayView2<f64>,
        train_y: &ArrayView2<f64>,
        train_yvar: Option<&ArrayView2<f64>>,
    ) -> Result<(), ENNError> {
        self.prepare_new_rows(train_x, train_y, train_yvar)?;
        if train_x.nrows() > 0 {
            self.observe_auto_metric(train_x, train_y)?;
            self.backend.append_rows(train_x, train_y, train_yvar)?;
            self.y_moments.accumulate(*train_y);
            self.num_obs = self.backend.len();
            self.refresh_y_scale();
            if self.num_obs >= self.moments_saved_obs + stats_chunk_rows(self.num_metrics) {
                self.save_moments()?;
            }
        }
        Ok(())
    }

    pub fn persist_index_to_disk(&self) -> Result<(), ENNError> {
        self.write_moments()?;
        self.backend.persist_index_to_disk()
    }

    pub fn len(&self) -> usize {
        self.num_obs
    }

    pub fn is_empty(&self) -> bool {
        self.num_obs == 0
    }

    pub fn num_outputs(&self) -> usize {
        self.num_metrics
    }

    pub fn metric_scale(&self) -> Option<Array1<f64>> {
        self.backend.metric_scale().ok().flatten()
    }

    pub fn is_scale_x(&self) -> bool {
        self.metric_scale().is_some()
    }

    pub fn neighbors(
        &self,
        x: &ArrayView2<f64>,
        k: i32,
        exclude_nearest: bool,
    ) -> Result<Array2<i64>, ENNError> {
        if x.ncols() != self.num_dim {
            return Err(ENNError::InvalidShape {
                expected: vec![x.nrows(), self.num_dim],
                got: vec![x.nrows(), x.ncols()],
            });
        }
        if k < 0 {
            return Err(ENNError::InvalidParameter(format!(
                "k must be non-negative, got {k}"
            )));
        }
        crate::util::check_finite_query(x)?;
        if self.num_obs == 0 {
            return Ok(Array2::zeros((x.nrows(), 0)));
        }
        let search_k = neighbor_search_k(self.num_obs, k as usize, exclude_nearest)?;
        if search_k == 0 {
            return Ok(Array2::zeros((x.nrows(), 0)));
        }
        let (dist2s, idx) = self.backend.search(x, search_k as i32, exclude_nearest)?;
        let candidates = candidates_from_search(&dist2s.view(), &idx.view());
        Ok(select_neighbors(candidates, k as usize, false).idx_padded())
    }

    pub(crate) fn y_scale(&self) -> &Array1<f64> {
        &self.y_scale
    }

    pub fn x_scale_row(&self) -> Array2<f64> {
        self.metric_scale()
            .unwrap_or_else(|| Array1::ones(self.num_dim))
            .insert_axis(ndarray::Axis(0))
    }

    pub fn y_scale_row(&self) -> Array2<f64> {
        self.y_scale.clone().insert_axis(ndarray::Axis(0))
    }

    pub(crate) fn num_obs(&self) -> usize {
        self.num_obs
    }

    pub fn num_dim(&self) -> usize {
        self.num_dim
    }

    pub fn num_metrics(&self) -> usize {
        self.num_metrics
    }

    pub fn has_yvar(&self) -> bool {
        self.num_obs > 0 && self.backend.has_yvar()
    }

    pub(crate) fn backend_search_with_y(
        &self,
        x: &ArrayView2<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> Result<ennbo_bpann::lsm::query::SearchWithYResult, ENNError> {
        self.backend.search_with_y(x, search_k, exclude_nearest)
    }
}

fn sync_obs_stats_from_backend(model: &mut EpistemicNearestNeighbors) -> Result<(), ENNError> {
    model.num_dim = model.backend.num_dim();
    model.num_metrics = model.backend.num_metrics();
    let n = model.backend.len();
    model.num_obs = n;
    if n == 0 {
        return Ok(());
    }
    let saved = YMoments::load(model.layout.work_dir(), n, model.num_metrics);
    let mut y_moments = saved.unwrap_or_else(|| YMoments::empty(model.num_metrics));
    let chunk = stats_chunk_rows(model.num_metrics);
    for start in (y_moments.num_obs()..n).step_by(chunk) {
        let y = model.backend.y_rows(start, (start + chunk).min(n))?;
        y_moments.accumulate(y.view());
    }
    model.y_moments = y_moments;
    model.refresh_y_scale();
    model.backend.ensure_index_sync()?;
    Ok(())
}

impl EpistemicNearestNeighbors {
    fn save_moments(&mut self) -> Result<(), ENNError> {
        self.write_moments()?;
        self.moments_saved_obs = self.num_obs;
        Ok(())
    }

    fn write_moments(&self) -> Result<(), ENNError> {
        self.y_moments.save(self.layout.work_dir())
    }
}

pub(crate) fn reject_yvar_for_counts(
    families: &[Likelihood],
    has_yvar: bool,
) -> Result<(), ENNError> {
    if has_yvar && families.iter().any(|f| !f.is_closed_form()) {
        return Err(ENNError::InvalidParameter(
            "train_yvar is not supported for count likelihood families (their noise is fixed)"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_enn_creation() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let train_y = array![[0.0], [1.0], [1.0], [2.0]];
        let model = crate::test_helpers::test_model(train_x, train_y, None, false);
        assert_eq!(model.len(), 4);
        assert_eq!(model.num_outputs(), 1);
    }

    #[test]
    fn store_is_written_to_work_dir_and_outlives_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let store = dir.path().join("store");
        let model = EpistemicNearestNeighbors::new(
            array![[0.0, 0.0], [1.0, 0.0]],
            array![[0.0], [1.0]],
            None,
            EnnLayout::new(&store, false).unwrap(),
        )
        .unwrap();
        assert_eq!(model.layout.work_dir(), store);
        assert!(store.join("metadata.json").exists());
        drop(model);
        assert!(store.join("metadata.json").exists());
    }

    #[test]
    fn search_rejects_wrong_dimension_and_nonpositive_k() {
        let model = crate::test_helpers::test_model(
            array![[0.0, 0.0], [1.0, 0.0]],
            array![[0.0], [1.0]],
            None,
            false,
        );
        let access = model.index_access();
        let wrong_dim = array![[0.0, 0.0, 0.0]];
        let right_dim = array![[0.0, 0.0]];
        assert!(access
            .neighbor_distances_and_indices(&wrong_dim.view(), 1, false)
            .is_err());
        assert!(access
            .neighbor_distances_and_indices(&right_dim.view(), 0, false)
            .is_err());
    }

    #[test]
    fn y_scale_ignores_a_constant_offset_including_rows_added_later() {
        let x = Array2::from_shape_fn((200, 1), |(i, _)| i as f64);
        let y = Array2::from_shape_fn((200, 1), |(i, _)| ((i * 37) % 101) as f64 / 101.0);
        let scale_of = |offset: f64| {
            let shifted = y.mapv(|v| v + offset);
            let mut model = crate::test_helpers::test_model(
                x.slice(ndarray::s![..100, ..]).to_owned(),
                shifted.slice(ndarray::s![..100, ..]).to_owned(),
                None,
                false,
            );
            model
                .add(
                    &x.slice(ndarray::s![100.., ..]),
                    &shifted.slice(ndarray::s![100.., ..]),
                    None,
                )
                .unwrap();
            model.y_scale()[0]
        };
        let reference = scale_of(0.0);
        for offset in [1e6, 1e8] {
            assert!(
                (scale_of(offset) / reference - 1.0).abs() < 1e-3,
                "offset {offset}"
            );
        }
    }

    #[test]
    fn test_enn_add() {
        let train_x = array![[0.0, 0.0], [1.0, 0.0]];
        let train_y = array![[0.0], [1.0]];
        let mut model = crate::test_helpers::test_model(train_x, train_y, None, false);
        model
            .add(&array![[0.0, 1.0]].view(), &array![[1.0]].view(), None)
            .unwrap();
        assert_eq!(model.len(), 3);
    }

    #[test]
    fn test_new_empty_and_row_accessors() {
        let dir = tempfile::tempdir().unwrap();
        let mut model = EpistemicNearestNeighbors::new_empty(
            2,
            1,
            crate::layout::EnnLayout::new(dir.path(), false).unwrap(),
        )
        .unwrap();
        model
            .add(&array![[1.0, 2.0]].view(), &array![[3.0]].view(), None)
            .unwrap();
        let x = model.rows().row_x(0).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12);
        let y = model.rows().row_y(0).unwrap();
        assert!((y[0] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn kiss_model_accessor_helpers() {
        let mut model = crate::test_helpers::test_model(
            array![[0.0, 0.0], [1.0, 0.0]],
            array![[0.0], [1.0]],
            None,
            false,
        );
        assert!(!model.is_scale_x());
        let _ = model.x_scale_row();
        model
            .add(&array![[0.5, 0.5]].view(), &array![[0.5]].view(), None)
            .unwrap();
    }

    #[test]
    fn disk_reopen_recomputes_stats_across_chunks() {
        let dir = tempfile::TempDir::new().unwrap();
        let metrics = 8;
        let n = stats_chunk_rows(metrics) + 1234;
        let x = Array2::from_shape_fn((n, 2), |(i, j)| ((i * 7 + j * 3) % 101) as f64 * 0.01);
        let y = Array2::from_shape_fn((n, metrics), |(i, j)| ((i * 13 + j) % 97) as f64 * 0.1);
        let built = EpistemicNearestNeighbors::new_with_storage(
            x,
            y,
            None,
            crate::layout::EnnLayout::new(dir.path().to_path_buf(), true).unwrap(),
            None,
        )
        .unwrap();
        let stats = |m: &EpistemicNearestNeighbors| (m.num_obs, m.y_moments.clone());
        let expected = stats(&built);
        drop(built);
        let reopened = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        assert_eq!(stats(&reopened), expected);
        drop(reopened);
        std::fs::remove_file(dir.path().join(crate::store_files::Y_MOMENTS_FILE)).unwrap();
        let rescanned = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        assert_eq!(stats(&rescanned), expected);
        assert!(stats_chunk_rows(1000) * 1000 * 8 <= STATS_CHUNK_BYTES);
        assert_eq!(stats_chunk_rows(usize::MAX / 16), 1);
    }

    #[test]
    fn reopen_scans_only_rows_added_after_the_saved_moments() {
        use crate::store_files::Y_MOMENTS_FILE;
        let dir = tempfile::TempDir::new().unwrap();
        let rows = |lo: usize, hi: usize| {
            let x = Array2::from_shape_fn((hi - lo, 2), |(i, j)| {
                (((lo + i) * 7 + j * 3) % 101) as f64 * 0.01
            });
            let y = Array2::from_shape_fn((hi - lo, 2), |(i, j)| {
                (((lo + i) * 13 + j) % 97) as f64 * 0.1
            });
            (x, y)
        };
        let (x, y) = rows(0, 300);
        let mut model = EpistemicNearestNeighbors::new_with_storage(
            x,
            y,
            None,
            crate::layout::EnnLayout::new(dir.path().to_path_buf(), true).unwrap(),
            None,
        )
        .unwrap();
        let at_300 = YMoments::load(dir.path(), 300, 2).unwrap();
        assert_eq!(at_300.num_obs(), 300);
        let (x, y) = rows(300, 500);
        model.add(&x.view(), &y.view(), None).unwrap();
        let stats = |m: &EpistemicNearestNeighbors| {
            (m.num_obs, m.y_moments.mean().unwrap(), m.y_scale.clone())
        };
        let expected = stats(&model);
        // 200 rows are fewer than one stats chunk, so the add leaves the saved moments at 300.
        assert_eq!(YMoments::load(dir.path(), 500, 2).unwrap().num_obs(), 300);
        model.persist_index_to_disk().unwrap();
        assert_eq!(YMoments::load(dir.path(), 500, 2).unwrap().num_obs(), 500);
        drop(model);
        type Stats = (usize, Array1<f64>, Array1<f64>);
        let close = |a: &Stats, b: &Stats| {
            a.0 == b.0
                && [(&a.1, &b.1), (&a.2, &b.2)].iter().all(|(u, v)| {
                    u.iter()
                        .zip(v.iter())
                        .all(|(p, q)| (p - q).abs() <= 1e-9 * q.abs().max(1.0))
                })
        };
        // Saved at 300 of 500 rows (as after a crash between append and save): rows 300..500 are added on reopen.
        at_300.save(dir.path()).unwrap();
        let reopened = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        assert!(close(&stats(&reopened), &expected));
        assert_eq!(YMoments::load(dir.path(), 500, 2).unwrap().num_obs(), 500);
        drop(reopened);
        // A file claiming more rows than the store holds is ignored: full scan.
        let mut bogus = YMoments::of_rows(Array2::from_elem((900, 2), 1e9).view());
        bogus.accumulate(Array2::from_elem((1, 2), 0.0).view());
        bogus.save(dir.path()).unwrap();
        let rescanned = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        assert!(close(&stats(&rescanned), &expected));
        drop(rescanned);
        std::fs::write(dir.path().join(Y_MOMENTS_FILE), "not json").unwrap();
        assert!(close(
            &stats(&EpistemicNearestNeighbors::open(dir.path()).unwrap()),
            &expected
        ));
    }
}
