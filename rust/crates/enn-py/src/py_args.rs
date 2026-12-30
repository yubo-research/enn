use ndarray::{Array2, ArrayView2, Ix2};
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::{PyMemoryError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

pub(crate) fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

pub(crate) fn enn_err(error: ennbo::ENNError) -> PyErr {
    match error {
        ennbo::ENNError::Io(_) => PyOSError::new_err(error.to_string()),
        ennbo::ENNError::WorkDirMismatch(_) => PyTypeError::new_err(error.to_string()),
        ennbo::ENNError::MemoryLimit(_) => PyMemoryError::new_err(error.to_string()),
        ennbo::ENNError::Internal(_) => PyRuntimeError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

pub(crate) fn matrix_view<'a>(
    name: &str,
    arr: &'a PyReadonlyArrayDyn<'_, f64>,
) -> PyResult<ArrayView2<'a, f64>> {
    let view = arr.as_array();
    let shape = view.shape().to_vec();
    view.into_dimensionality::<Ix2>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be 2-dimensional, got shape {shape:?}"))
    })
}

pub(crate) fn row_outputs<'a>(
    y: &'a PyReadonlyArrayDyn<'_, f64>,
    yvar: Option<&'a PyReadonlyArrayDyn<'_, f64>>,
    num_trials: Option<&'a [u64]>,
) -> PyResult<ennbo::RowOutputs<'a>> {
    Ok(ennbo::RowOutputs {
        y: matrix_view("train_y", y)?,
        yvar: yvar.map(|v| matrix_view("train_yvar", v)).transpose()?,
        num_trials,
    })
}

pub(crate) fn owned_matrix(name: &str, arr: &PyReadonlyArrayDyn<f64>) -> PyResult<Array2<f64>> {
    let view = matrix_view(name, arr)?;
    if view.nrows() == 0 || view.ncols() == 0 {
        return Ok(Array2::zeros(view.raw_dim()));
    }
    Ok(view.to_owned())
}

pub(crate) fn optional_f64(
    dict: &Bound<'_, pyo3::types::PyDict>,
    key: &str,
) -> PyResult<Option<f64>> {
    match dict.get_item(key)? {
        Some(v) => Ok(Some(v.extract()?)),
        None => Ok(None),
    }
}

pub(crate) fn optional_usize(
    dict: &Bound<'_, pyo3::types::PyDict>,
    key: &str,
) -> PyResult<Option<usize>> {
    match dict.get_item(key)? {
        Some(v) => Ok(Some(v.extract()?)),
        None => Ok(None),
    }
}

pub(crate) fn optional_bool(
    dict: &Bound<'_, pyo3::types::PyDict>,
    key: &str,
) -> PyResult<Option<bool>> {
    match dict.get_item(key)? {
        Some(v) => Ok(Some(v.extract()?)),
        None => Ok(None),
    }
}
