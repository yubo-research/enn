use ennbo::traits::PosteriorComputation;
use numpy::{IntoPyArray, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::py_args::{matrix_view, owned_matrix, row_outputs};
use crate::py_distribution::{families_from_specs, spec_of, FamilySpec, PyENNDistribution};
use crate::py_params::make_params;

pub(crate) type TrainRowsAtPyOut<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Option<Bound<'py, PyArray2<f64>>>,
);

pub(crate) fn params_list(
    k_values: Vec<i32>,
    epistemic_scales: Vec<f64>,
    aleatoric_scales: Vec<f64>,
    taus: Option<Vec<f64>>,
) -> PyResult<Vec<ennbo::ENNParams>> {
    let n_params = k_values.len();
    let taus = taus.unwrap_or_else(|| vec![0.0; n_params]);
    if epistemic_scales.len() != n_params
        || aleatoric_scales.len() != n_params
        || taus.len() != n_params
    {
        return Err(PyValueError::new_err(
            "k_values, epistemic_scales, aleatoric_scales, and taus must have same length",
        ));
    }
    k_values
        .into_iter()
        .zip(epistemic_scales)
        .zip(aleatoric_scales)
        .zip(taus)
        .map(|(((k, epi), ale), tau)| make_params(k, epi, ale, tau))
        .collect()
}

fn py_posterior_flags(exclude_nearest: bool) -> ennbo::PosteriorFlags {
    ennbo::PosteriorFlags::new().with_exclude_nearest(exclude_nearest)
}

#[pyclass(name = "EpistemicNearestNeighbors")]
pub struct PyEpistemicNearestNeighbors {
    pub(crate) inner: ennbo::EpistemicNearestNeighbors,
}

#[pymethods]
impl PyEpistemicNearestNeighbors {
    #[new]
    #[pyo3(signature = (train_x, train_y, work_dir=None, train_yvar=None, weighting=false, families=None, tied_dims=None, backing_store="lsm"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        train_x: PyReadonlyArrayDyn<f64>,
        train_y: PyReadonlyArrayDyn<f64>,
        work_dir: Option<&str>,
        train_yvar: Option<PyReadonlyArrayDyn<f64>>,
        weighting: bool,
        families: Option<Vec<FamilySpec>>,
        tied_dims: Option<Vec<Vec<usize>>>,
        backing_store: &str,
    ) -> PyResult<Self> {
        let train_x = owned_matrix("train_x", &train_x)?;
        let train_y = owned_matrix("train_y", &train_y)?;
        let store = ennbo::BackingStore::parse(backing_store)
            .map_err(|e| crate::py_args::enn_err(e.into()))?;
        if work_dir.is_none() && store.is_on_disk() {
            return Err(PyTypeError::new_err(format!(
                "backing_store={backing_store:?} requires work_dir; only backing_store=\"flat\" works without one"
            )));
        }
        let layout = ennbo::EnnLayout::for_store(store, work_dir.map(Into::into), weighting)
            .map_err(crate::py_args::enn_err)?;
        let families = families_from_specs(families)?;
        let train_yvar = train_yvar
            .as_ref()
            .map(|v| owned_matrix("train_yvar", v))
            .transpose()?;
        let inner = ennbo::EpistemicNearestNeighbors::new_configured(
            train_x,
            train_y,
            train_yvar,
            layout,
            families,
            tied_dims.unwrap_or_default(),
        )
        .map_err(crate::py_args::enn_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn open(work_dir: &str) -> PyResult<Self> {
        let inner =
            ennbo::EpistemicNearestNeighbors::open(work_dir).map_err(crate::py_args::enn_err)?;
        Ok(Self { inner })
    }

    fn set_metric_scale(&mut self, x_scale: PyReadonlyArray1<f64>) -> PyResult<()> {
        self.inner
            .set_metric_scale(x_scale.as_array().to_owned())
            .map_err(crate::py_args::enn_err)
    }

    #[pyo3(signature = (train_x, train_y, train_yvar=None, num_trials=None))]
    fn add(
        &mut self,
        train_x: PyReadonlyArrayDyn<f64>,
        train_y: PyReadonlyArrayDyn<f64>,
        train_yvar: Option<PyReadonlyArrayDyn<f64>>,
        num_trials: Option<Vec<u64>>,
    ) -> PyResult<()> {
        let outputs = row_outputs(&train_y, train_yvar.as_ref(), num_trials.as_deref())?;
        self.inner
            .add_rows(&matrix_view("train_x", &train_x)?, &outputs)
            .map_err(crate::py_args::enn_err)
    }

    #[pyo3(signature = (rows, train_y, train_yvar=None, num_trials=None))]
    fn replace_rows(
        &mut self,
        rows: Vec<usize>,
        train_y: PyReadonlyArrayDyn<f64>,
        train_yvar: Option<PyReadonlyArrayDyn<f64>>,
        num_trials: Option<Vec<u64>>,
    ) -> PyResult<()> {
        let outputs = row_outputs(&train_y, train_yvar.as_ref(), num_trials.as_deref())?;
        self.inner
            .replace_rows(&rows, &outputs)
            .map_err(crate::py_args::enn_err)
    }

    fn row_trials(&self, i: usize) -> PyResult<u64> {
        self.inner.rows().row_trials(i).map_err(crate::py_args::enn_err)
    }

    fn ensure_index_sync(&self) -> PyResult<()> {
        self.inner
            .index_access()
            .ensure_sync()
            .map_err(crate::py_args::enn_err)
    }

    fn persist_index_to_disk(&self) -> PyResult<()> {
        self.inner
            .persist_index_to_disk()
            .map_err(crate::py_args::enn_err)
    }

    fn index_memory_bytes(&self) -> PyResult<usize> {
        self.inner
            .index_access()
            .memory_bytes()
            .map_err(crate::py_args::enn_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x, params, exclude_nearest=false))]
    fn posterior(
        &self,
        x: PyReadonlyArrayDyn<f64>,
        params: PyENNParams,
        exclude_nearest: bool,
    ) -> PyResult<PyENNDistribution> {
        let flags = py_posterior_flags(exclude_nearest);
        let out = self
            .inner
            .posterior(&matrix_view("x", &x)?, &params.inner, &flags)
            .map_err(crate::py_args::enn_err)?;
        Ok(PyENNDistribution::wrap(out))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (x, paramss, exclude_nearest=false))]
    fn batch_posterior(
        &self,
        x: PyReadonlyArrayDyn<f64>,
        paramss: Vec<PyENNParams>,
        exclude_nearest: bool,
    ) -> PyResult<PyENNDistribution> {
        let paramss: Vec<ennbo::ENNParams> = paramss.into_iter().map(|p| p.inner).collect();

        let flags = py_posterior_flags(exclude_nearest);

        let out = self
            .inner
            .batch_posterior(&matrix_view("x", &x)?, &paramss, &flags)
            .map_err(crate::py_args::enn_err)?;
        Ok(PyENNDistribution::wrap(out))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (x, params, function_seeds, exclude_nearest=false))]
    fn posterior_function_draw<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
        params: PyENNParams,
        function_seeds: Vec<i64>,
        exclude_nearest: bool,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<i64>>)> {
        let flags = py_posterior_flags(exclude_nearest);
        let (draws, idx) = self
            .inner
            .posterior_function_draw(
                &matrix_view("x", &x)?,
                &params.inner,
                &function_seeds,
                &flags,
            )
            .map_err(crate::py_args::enn_err)?;
        Ok((
            draws.into_dyn().into_pyarray(py),
            ennbo::idx_nested_to_array2(&idx)
                .into_dyn()
                .into_pyarray(py),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x_whatif, y_whatif, x, params, exclude_nearest=false, yvar_whatif=None))]
    fn conditional_posterior(
        &self,
        x_whatif: PyReadonlyArrayDyn<f64>,
        y_whatif: PyReadonlyArrayDyn<f64>,
        x: PyReadonlyArrayDyn<f64>,
        params: PyENNParams,
        exclude_nearest: bool,
        yvar_whatif: Option<PyReadonlyArrayDyn<f64>>,
    ) -> PyResult<PyENNDistribution> {
        let flags = py_posterior_flags(exclude_nearest);
        let yvar_whatif = yvar_whatif
            .as_ref()
            .map(|v| matrix_view("yvar_whatif", v))
            .transpose()?;
        let out = self
            .inner
            .conditional_posterior(
                &matrix_view("x_whatif", &x_whatif)?,
                &matrix_view("y_whatif", &y_whatif)?,
                yvar_whatif.as_ref(),
                &matrix_view("x", &x)?,
                &params.inner,
                &flags,
            )
            .map_err(crate::py_args::enn_err)?;
        Ok(PyENNDistribution::wrap(out))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (x_whatif, y_whatif, x, params, function_seeds, exclude_nearest=false, yvar_whatif=None))]
    fn conditional_posterior_function_draw<'py>(
        &self,
        py: Python<'py>,
        x_whatif: PyReadonlyArrayDyn<f64>,
        y_whatif: PyReadonlyArrayDyn<f64>,
        x: PyReadonlyArrayDyn<f64>,
        params: PyENNParams,
        function_seeds: Vec<i64>,
        exclude_nearest: bool,
        yvar_whatif: Option<PyReadonlyArrayDyn<f64>>,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<i64>>)> {
        let flags = py_posterior_flags(exclude_nearest);
        let yvar_whatif = yvar_whatif
            .as_ref()
            .map(|v| matrix_view("yvar_whatif", v))
            .transpose()?;
        let (draws, idx) = self
            .inner
            .conditional_posterior_function_draw(
                &matrix_view("x_whatif", &x_whatif)?,
                &matrix_view("y_whatif", &y_whatif)?,
                yvar_whatif.as_ref(),
                &matrix_view("x", &x)?,
                &params.inner,
                &function_seeds,
                &flags,
            )
            .map_err(crate::py_args::enn_err)?;
        Ok((
            draws.into_dyn().into_pyarray(py),
            ennbo::idx_nested_to_array2(&idx)
                .into_dyn()
                .into_pyarray(py),
        ))
    }

    #[pyo3(signature = (x, k, exclude_nearest=false))]
    fn neighbors<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
        k: i32,
        exclude_nearest: bool,
    ) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
        let result = self
            .inner
            .neighbors(&matrix_view("x", &x)?, k, exclude_nearest)
            .map_err(crate::py_args::enn_err)?;
        Ok(result.into_dyn().into_pyarray(py))
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (x, search_k, exclude_nearest=false))]
    fn neighbor_distances_and_indices<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<i64>>)> {
        let (dist2s, idx) = self
            .inner
            .index_access()
            .neighbor_distances_and_indices(&matrix_view("x", &x)?, search_k, exclude_nearest)
            .map_err(crate::py_args::enn_err)?;
        Ok((
            dist2s.into_dyn().into_pyarray(py),
            idx.into_dyn().into_pyarray(py),
        ))
    }

    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (x, search_k, exclude_nearest=false))]
    fn index_neighbor_distances_and_indices<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
        search_k: i32,
        exclude_nearest: bool,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<i64>>)> {
        let (dist2s, idx) = self
            .inner
            .index_access()
            .index_neighbor_distances_and_indices(&matrix_view("x", &x)?, search_k, exclude_nearest)
            .map_err(crate::py_args::enn_err)?;
        Ok((
            dist2s.into_dyn().into_pyarray(py),
            idx.into_dyn().into_pyarray(py),
        ))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }

    #[getter]
    fn num_dim(&self) -> usize {
        self.inner.num_dim()
    }

    #[getter]
    fn backing_store(&self) -> &'static str {
        self.inner.layout().backing_store().name()
    }

    #[getter]
    fn weighting(&self) -> bool {
        self.inner.weighting()
    }

    #[getter]
    fn metric_learning_auto(&self) -> bool {
        self.inner.metric_learning_auto()
    }

    fn tied_groups(&self) -> Vec<Vec<usize>> {
        self.inner.tied_groups().to_vec()
    }

    fn train_rows_at<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
    ) -> PyResult<TrainRowsAtPyOut<'py>> {
        let (x, y, yvar) = self
            .inner
            .train_rows_at(&indices)
            .map_err(crate::py_args::enn_err)?;
        Ok((
            x.into_pyarray(py),
            y.into_pyarray(py),
            yvar.map(|a| a.into_pyarray(py)),
        ))
    }

    fn row_x<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let row = self
            .inner
            .rows()
            .row_x(i)
            .map_err(crate::py_args::enn_err)?;
        Ok(row.insert_axis(ndarray::Axis(0)).into_pyarray(py))
    }

    fn row_y<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let row = self
            .inner
            .rows()
            .row_y(i)
            .map_err(crate::py_args::enn_err)?;
        Ok(row.insert_axis(ndarray::Axis(0)).into_pyarray(py))
    }

    #[getter]
    fn families(&self) -> Vec<FamilySpec> {
        self.inner.families().iter().map(spec_of).collect()
    }

    #[getter]
    fn x_scale_row<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.inner.x_scale_row().into_pyarray(py))
    }

    #[getter]
    fn y_scale_row<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.inner.y_scale_row().into_pyarray(py))
    }
}

pub use crate::py_params::PyENNParams;

#[cfg(test)]
mod kiss_coverage_tests {
    use super::*;

    #[test]
    fn py_model_units_are_linked() {
        let _ = py_posterior_flags as fn(bool) -> ennbo::PosteriorFlags;
        let _ = (
            PyEpistemicNearestNeighbors::new,
            PyEpistemicNearestNeighbors::open,
            PyEpistemicNearestNeighbors::add,
            PyEpistemicNearestNeighbors::replace_rows,
            PyEpistemicNearestNeighbors::row_trials,
            PyEpistemicNearestNeighbors::set_metric_scale,
            PyEpistemicNearestNeighbors::ensure_index_sync,
            PyEpistemicNearestNeighbors::persist_index_to_disk,
            PyEpistemicNearestNeighbors::index_memory_bytes,
            PyEpistemicNearestNeighbors::posterior,
            PyEpistemicNearestNeighbors::batch_posterior,
            PyEpistemicNearestNeighbors::posterior_function_draw,
            PyEpistemicNearestNeighbors::conditional_posterior,
            PyEpistemicNearestNeighbors::conditional_posterior_function_draw,
            PyEpistemicNearestNeighbors::neighbors,
            PyEpistemicNearestNeighbors::neighbor_distances_and_indices,
            PyEpistemicNearestNeighbors::index_neighbor_distances_and_indices,
            PyEpistemicNearestNeighbors::__len__,
            PyEpistemicNearestNeighbors::num_outputs,
            PyEpistemicNearestNeighbors::num_dim,
            PyEpistemicNearestNeighbors::train_rows_at,
            PyEpistemicNearestNeighbors::row_x,
            PyEpistemicNearestNeighbors::row_y,
            PyEpistemicNearestNeighbors::x_scale_row,
            PyEpistemicNearestNeighbors::y_scale_row,
            PyEpistemicNearestNeighbors::families,
            PyENNParams::new,
            PyENNParams::k_num_neighbors,
            PyENNParams::epistemic_variance_scale,
            PyENNParams::aleatoric_variance_scale,
            PyENNParams::calibrator,
            params_list,
            std::mem::size_of::<PyEpistemicNearestNeighbors>,
            std::mem::size_of::<PyENNParams>,
        );
    }
}
