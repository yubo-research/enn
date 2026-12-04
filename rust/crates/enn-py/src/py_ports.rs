use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (mu, y, se=None))]
#[allow(clippy::type_complexity)]
pub fn fit_affine<'py>(
    py: Python<'py>,
    mu: PyReadonlyArray2<f64>,
    y: PyReadonlyArray2<f64>,
    se: Option<PyReadonlyArray2<f64>>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let se_owned = se.as_ref().map(|v| v.as_array().to_owned());
    let cal = ennbo::calibration::AffineCalibrator::fit(
        mu.as_array().view(),
        y.as_array().view(),
        se_owned.as_ref().map(|v| v.view()),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        cal.a.into_pyarray(py),
        cal.b.into_pyarray(py),
        cal.c.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn z_crit(level: f64) -> PyResult<f64> {
    ennbo::distribution::z_crit(level).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
pub fn ackley_core<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<f64>,
    a: f64,
    b: f64,
    c: f64,
) -> Bound<'py, PyArray1<f64>> {
    let y = ennbo::benchmarks::ackley_core(x.as_array().view(), a, b, c);
    y.into_pyarray(py)
}

fn vec_of(a: PyReadonlyArray1<f64>) -> Vec<f64> {
    a.as_array().iter().copied().collect()
}

#[pyfunction]
pub fn affine_map_mu<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<f64>,
    b: PyReadonlyArray1<f64>,
    mu: PyReadonlyArrayDyn<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let out = ennbo::calibration_shapes::map_mu_any_rank(&vec_of(a), &vec_of(b), &mu.as_array())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn affine_map_draws<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<f64>,
    b: PyReadonlyArray1<f64>,
    c: PyReadonlyArray1<f64>,
    draws: PyReadonlyArrayDyn<f64>,
    mu: PyReadonlyArrayDyn<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (a, b, c) = (vec_of(a), vec_of(b), vec_of(c));
    let out = ennbo::calibration_shapes::map_draws_any_rank(
        &ennbo::calibration_shapes::AffineCoefficients {
            a: &a,
            b: &b,
            c: &c,
        },
        &draws.as_array(),
        &mu.as_array(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn choose_indices(n: usize, p: usize, seed: u64) -> PyResult<Vec<usize>> {
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    if p > n {
        return Err(PyValueError::new_err("p > n"));
    }
    let mut rng = StdRng::seed_from_u64(seed);
    Ok(ennbo::calibration::sample_prefix(n, p, &mut rng))
}

#[pyfunction]
pub fn separable_unimodal<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<f64>,
) -> Bound<'py, PyArray2<f64>> {
    ennbo::benchmarks::separable_unimodal(x.as_array().view()).into_pyarray(py)
}

#[pyclass(name = "Ackley")]
pub struct PyAckley {
    inner: ennbo::Ackley,
}

#[pymethods]
impl PyAckley {
    #[new]
    fn new(noise: f64, seed: u64) -> Self {
        Self {
            inner: ennbo::Ackley::new(noise, seed),
        }
    }

    #[getter]
    #[allow(clippy::let_and_return)]
    fn noise(&self) -> f64 {
        let noise = self.inner.noise();
        noise
    }

    #[getter]
    #[allow(clippy::let_and_return)]
    fn bounds(&self) -> [f64; 2] {
        let bounds = self.inner.bounds();
        bounds
    }

    fn evaluate<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.inner.evaluate(x.as_array()).into_pyarray(py)
    }
}

#[pyclass(name = "DoubleAckley")]
pub struct PyDoubleAckley {
    inner: ennbo::DoubleAckley,
}

#[pymethods]
impl PyDoubleAckley {
    #[new]
    fn new(noise: f64, seed: u64) -> Self {
        Self {
            inner: ennbo::DoubleAckley::new(noise, seed),
        }
    }

    #[getter]
    fn noise(&self) -> f64 {
        self.inner.noise()
    }

    #[getter]
    fn bounds(&self) -> [f64; 2] {
        self.inner.bounds()
    }

    fn evaluate<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let out = self
            .inner
            .evaluate(x.as_array())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}
