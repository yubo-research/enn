use ndarray::{Array2, ArrayD};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn as_2d(arr: &ArrayD<f64>) -> Array2<f64> {
    let rows = if arr.ndim() == 1 {
        arr.len()
    } else {
        arr.shape()[0]
    };
    let cols = if arr.ndim() == 1 { 1 } else { arr.shape()[1] };
    Array2::from_shape_vec((rows, cols), arr.iter().copied().collect()).expect("2d")
}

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
        cal.a.into_pyarray_bound(py),
        cal.b.into_pyarray_bound(py),
        cal.c.into_pyarray_bound(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (mu, se, num_samples, seed, y_bounds=None, clip=None))]
pub fn sample_normal<'py>(
    py: Python<'py>,
    mu: PyReadonlyArray2<f64>,
    se: PyReadonlyArray2<f64>,
    num_samples: usize,
    seed: u64,
    y_bounds: Option<PyReadonlyArray2<f64>>,
    clip: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mu_d = mu.as_array().to_owned().into_dyn();
    let se_d = se.as_array().to_owned().into_dyn();
    let bounds = y_bounds.as_ref().map(|v| v.as_array().to_owned());
    let out =
        ennbo::normal_sample::sample_normal(&mu_d, &se_d, bounds.as_ref(), num_samples, seed, clip)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let rows = mu.as_array().nrows();
    let cols = mu.as_array().ncols();
    let flat: Vec<f64> = out.iter().copied().collect();
    let arr = Array2::from_shape_vec((rows, cols * num_samples), flat)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray_bound(py))
}

#[pyfunction]
pub fn z_crit(level: f64) -> PyResult<f64> {
    ennbo::normal_sample::z_crit(level).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (mu, se, level, y_bounds=None))]
#[allow(clippy::type_complexity)]
pub fn confidence_interval<'py>(
    py: Python<'py>,
    mu: PyReadonlyArray2<f64>,
    se: PyReadonlyArray2<f64>,
    level: f64,
    y_bounds: Option<PyReadonlyArray2<f64>>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let mu_d = mu.as_array().to_owned().into_dyn();
    let se_d = se.as_array().to_owned().into_dyn();
    let bounds = y_bounds.as_ref().map(|v| v.as_array().to_owned());
    let (lo, hi) = ennbo::normal_sample::confidence_interval(&mu_d, &se_d, bounds.as_ref(), level)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        as_2d(&lo).into_pyarray_bound(py),
        as_2d(&hi).into_pyarray_bound(py),
    ))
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
    y.into_pyarray_bound(py)
}

fn owned_bounds(bounds: &Option<PyReadonlyArray2<f64>>) -> Option<Array2<f64>> {
    bounds.as_ref().map(|v| v.as_array().to_owned())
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
    Ok(out.into_pyarray_bound(py))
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
    Ok(out.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (y, mu, se, y_bounds=None))]
pub fn censored_normal_loglik(
    y: PyReadonlyArray2<f64>,
    mu: PyReadonlyArray2<f64>,
    se: PyReadonlyArray2<f64>,
    y_bounds: Option<PyReadonlyArray2<f64>>,
) -> PyResult<f64> {
    let (y, mu, se) = (y.as_array(), mu.as_array(), se.as_array());
    if y.shape() != mu.shape() || y.shape() != se.shape() {
        return Err(PyValueError::new_err("y, mu and se must share one shape"));
    }
    let bounds = match owned_bounds(&y_bounds) {
        Some(b) => {
            ennbo::validate_bounds(&b, y.ncols())
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            b
        }
        None => ennbo::unbounded_bounds(y.ncols()),
    };
    if se.iter().any(|&s| s.is_nan() || s <= 0.0) {
        return Err(PyValueError::new_err("se must be positive"));
    }
    let mut total = 0.0;
    for i in 0..y.nrows() {
        for j in 0..y.ncols() {
            total += ennbo::y_bounds::censored_normal_logpdf(
                y[[i, j]],
                mu[[i, j]],
                se[[i, j]],
                bounds[[j, 0]],
                bounds[[j, 1]],
            );
        }
    }
    Ok(total / (y.len().max(1) as f64))
}

#[pyfunction]
#[pyo3(signature = (a, b, c, mu, se_epi, se_ale))]
#[allow(clippy::type_complexity)]
pub fn affine_apply<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<f64>,
    b: PyReadonlyArray1<f64>,
    c: PyReadonlyArray1<f64>,
    mu: PyReadonlyArray2<f64>,
    se_epi: PyReadonlyArray2<f64>,
    se_ale: PyReadonlyArray2<f64>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let (mu_p, se, epi, ale) = ennbo::calibration::apply_normal(
        &vec_of(a),
        &vec_of(b),
        &vec_of(c),
        mu.as_array().view(),
        se_epi.as_array().view(),
        se_ale.as_array().view(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        mu_p.into_pyarray_bound(py),
        se.into_pyarray_bound(py),
        epi.into_pyarray_bound(py),
        ale.into_pyarray_bound(py),
    ))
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
    ennbo::benchmarks::separable_unimodal(x.as_array().view()).into_pyarray_bound(py)
}

#[pyclass(name = "ENNNormal")]
pub struct PyENNNormal {
    inner: ennbo::ENNNormal,
}

#[pymethods]
impl PyENNNormal {
    #[new]
    #[pyo3(signature = (mu, se, se_epi, se_ale, idx=None, y_bounds=None))]
    fn new(
        mu: PyReadonlyArrayDyn<f64>,
        se: PyReadonlyArrayDyn<f64>,
        se_epi: PyReadonlyArrayDyn<f64>,
        se_ale: PyReadonlyArrayDyn<f64>,
        idx: Option<PyReadonlyArray2<i64>>,
        y_bounds: Option<PyReadonlyArray2<f64>>,
    ) -> Self {
        let mut inner = ennbo::ENNNormal::new(
            mu.as_array().to_owned(),
            se.as_array().to_owned(),
            se_epi.as_array().to_owned(),
            se_ale.as_array().to_owned(),
            idx.map(|v| v.as_array().to_owned()),
        );
        if let Some(bounds) = y_bounds {
            inner = inner.with_y_bounds(bounds.as_array().to_owned());
        }
        Self { inner }
    }

    #[getter]
    fn mu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.mu.clone().into_pyarray_bound(py)
    }

    #[getter]
    fn se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.se.clone().into_pyarray_bound(py)
    }

    #[getter]
    fn se_epi<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.se_epi.clone().into_pyarray_bound(py)
    }

    #[getter]
    fn se_ale<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.se_ale.clone().into_pyarray_bound(py)
    }

    #[getter]
    fn idx<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<i64>>> {
        self.inner
            .idx
            .as_ref()
            .map(|v| v.clone().into_dyn().into_pyarray_bound(py))
    }

    #[getter]
    fn y_bounds<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<f64>>> {
        self.inner
            .y_bounds
            .as_ref()
            .map(|v| v.clone().into_dyn().into_pyarray_bound(py))
    }

    #[pyo3(signature = (num_samples, seed, clip=None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        seed: u64,
        clip: Option<f64>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let draws = self
            .inner
            .sample(num_samples, seed, clip)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(draws.into_pyarray_bound(py))
    }

    #[pyo3(signature = (level=0.95))]
    #[allow(clippy::type_complexity)]
    fn confidence_interval<'py>(
        &self,
        py: Python<'py>,
        level: f64,
    ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
        let (lo, hi) = self
            .inner
            .confidence_interval(level)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((lo.into_pyarray_bound(py), hi.into_pyarray_bound(py)))
    }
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
        self.inner.evaluate(x.as_array()).into_pyarray_bound(py)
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
        Ok(out.into_pyarray_bound(py))
    }
}
