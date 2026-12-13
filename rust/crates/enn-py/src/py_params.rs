use numpy::{PyArray1, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

pub(crate) type PyCalibratorCoefficients<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

type PyCalibratorArgument<'py> = (
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);

fn calibrator_from_argument(
    calibrator: Option<PyCalibratorArgument<'_>>,
) -> PyResult<Option<Arc<ennbo::calibration::AffineCalibrator>>> {
    calibrator
        .map(|(a, b, c)| {
            ennbo::calibration::AffineCalibrator::from_coefficients(
                a.as_array(),
                b.as_array(),
                c.as_array(),
            )
            .map(Arc::new)
            .map_err(|e| PyValueError::new_err(e.to_string()))
        })
        .transpose()
}

pub(crate) fn make_params(
    k_num_neighbors: i32,
    epistemic_variance_scale: f64,
    aleatoric_variance_scale: f64,
    tau: f64,
) -> PyResult<ennbo::ENNParams> {
    ennbo::ENNParams::new(
        k_num_neighbors,
        epistemic_variance_scale,
        aleatoric_variance_scale,
    )
    .and_then(|p| p.with_tau(tau))
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass(name = "ENNParams", from_py_object)]
#[derive(Clone)]
pub struct PyENNParams {
    pub(crate) inner: ennbo::ENNParams,
}

#[pymethods]
impl PyENNParams {
    #[new]
    #[pyo3(signature = (k_num_neighbors, epistemic_variance_scale, aleatoric_variance_scale, calibrator=None, tau=0.0))]
    pub(crate) fn new(
        k_num_neighbors: i32,
        epistemic_variance_scale: f64,
        aleatoric_variance_scale: f64,
        calibrator: Option<PyCalibratorArgument<'_>>,
        tau: f64,
    ) -> PyResult<Self> {
        let inner = make_params(
            k_num_neighbors,
            epistemic_variance_scale,
            aleatoric_variance_scale,
            tau,
        )?
        .with_calibrator(calibrator_from_argument(calibrator)?);
        Ok(Self { inner })
    }

    #[getter]
    pub(crate) fn k_num_neighbors(&self) -> i32 {
        self.inner.k_num_neighbors
    }

    #[getter]
    pub(crate) fn epistemic_variance_scale(&self) -> f64 {
        self.inner.epistemic_variance_scale
    }

    #[getter]
    pub(crate) fn aleatoric_variance_scale(&self) -> f64 {
        self.inner.aleatoric_variance_scale
    }

    #[getter]
    pub(crate) fn tau(&self) -> f64 {
        self.inner.tau
    }

    #[getter]
    pub(crate) fn calibrator<'py>(&self, py: Python<'py>) -> Option<PyCalibratorCoefficients<'py>> {
        self.inner.calibrator.as_ref().map(|cal| {
            (
                cal.a.to_pyarray(py),
                cal.b.to_pyarray(py),
                cal.c.to_pyarray(py),
            )
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "ENNParams(k={}, epi={:.4}, ale={:.4}, tau={:.4})",
            self.inner.k_num_neighbors,
            self.inner.epistemic_variance_scale,
            self.inner.aleatoric_variance_scale,
            self.inner.tau
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repr_displays_scales_and_neighborhood() {
        let params = PyENNParams {
            inner: ennbo::ENNParams::new(3, 1.0, 0.5).unwrap(),
        };
        assert_eq!(params.__repr__(), "ENNParams(k=3, epi=1.0000, ale=0.5000, tau=0.0000)");
    }
}
