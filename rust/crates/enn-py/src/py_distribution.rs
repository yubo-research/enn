use ennbo::{ENNDistribution, Likelihood, Uncertainty};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub type FamilySpec = (String, Option<u32>, Option<f64>, Option<f64>);

pub(crate) fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

pub(crate) fn family_from_spec(spec: &FamilySpec) -> PyResult<Likelihood> {
    let (name, num_trials, lo, hi) = spec;
    Likelihood::from_parts(name, *num_trials, *lo, *hi).map_err(err)
}

pub(crate) fn families_from_specs(specs: Option<Vec<FamilySpec>>) -> PyResult<Option<Vec<Likelihood>>> {
    specs
        .map(|v| v.iter().map(family_from_spec).collect::<PyResult<Vec<_>>>())
        .transpose()
}

pub(crate) fn spec_of(family: &Likelihood) -> FamilySpec {
    let (name, num_trials, lo, hi) = family.parts();
    (name.into(), num_trials, lo, hi)
}

fn kind_of(kind: Option<&str>) -> PyResult<Uncertainty> {
    kind.map_or(Ok(Uncertainty::default()), |k| Uncertainty::from_name(k).map_err(err))
}

type Bounds<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

#[pyclass(name = "ENNDistribution")]
pub struct PyENNDistribution {
    pub(crate) inner: ENNDistribution,
}

impl PyENNDistribution {
    pub(crate) fn wrap(inner: ENNDistribution) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyENNDistribution {
    #[getter]
    fn families(&self) -> Vec<FamilySpec> {
        self.inner.families().iter().map(spec_of).collect()
    }

    #[getter]
    fn is_closed_form(&self) -> bool {
        self.inner.is_closed_form()
    }

    #[getter]
    fn idx<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArrayDyn<i64>>> {
        self.inner.idx().map(|v| v.clone().into_dyn().into_pyarray(py))
    }

    fn natural_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.mean().into_pyarray(py)
    }

    fn latent_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
        self.inner.latent_mean().clone().into_pyarray(py)
    }

    #[pyo3(signature = (kind=None))]
    fn latent_se<'py>(&self, py: Python<'py>, kind: Option<&str>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        Ok(self.inner.latent_se(kind_of(kind)?).into_pyarray(py))
    }

    #[pyo3(signature = (level, kind=None))]
    fn confidence_bounds<'py>(&self, py: Python<'py>, level: f64, kind: Option<&str>) -> PyResult<Bounds<'py>> {
        let (lo, hi) = self.inner.confidence_bounds(level, kind_of(kind)?).map_err(err)?;
        Ok((lo.into_pyarray(py), hi.into_pyarray(py)))
    }

    #[pyo3(signature = (level, kind=None))]
    fn latent_confidence_bounds<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        kind: Option<&str>,
    ) -> PyResult<Bounds<'py>> {
        let (lo, hi) = self.inner.latent_confidence_bounds(level, kind_of(kind)?).map_err(err)?;
        Ok((lo.into_pyarray(py), hi.into_pyarray(py)))
    }

    #[pyo3(signature = (num_samples, seed, kind=None, clip=None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        seed: u64,
        kind: Option<&str>,
        clip: Option<f64>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let draws = self.inner.sample(num_samples, seed, kind_of(kind)?, clip).map_err(err)?;
        Ok(draws.into_pyarray(py))
    }

    fn log_prob<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArrayDyn<f64>,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        Ok(self.inner.log_prob(&y.as_array()).map_err(err)?.into_pyarray(py))
    }

    fn calibrated(
        &self,
        a: PyReadonlyArray1<f64>,
        b: PyReadonlyArray1<f64>,
        c: PyReadonlyArray1<f64>,
    ) -> PyResult<Self> {
        let cal = ennbo::AffineCalibrator::from_coefficients(a.as_array(), b.as_array(), c.as_array())
            .map_err(err)?;
        let mut out = self.inner.clone();
        ennbo::surrogate_affine::calibrate_distribution(&cal, &mut out).map_err(err)?;
        Ok(Self::wrap(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_round_trip_every_family() {
        assert_eq!(spec_of(&Likelihood::Gaussian).0, "gaussian");
        let censored = Likelihood::censored(0.0, f64::INFINITY).unwrap();
        let c = spec_of(&censored);
        assert_eq!((c.0.as_str(), c.2, c.3), ("censored", Some(0.0), Some(f64::INFINITY)));
        assert_eq!(spec_of(&Likelihood::Binomial { num_trials: 4 }).1, Some(4));
        assert_eq!(spec_of(&Likelihood::Poisson).0, "poisson");
        let _ = (family_from_spec, families_from_specs, PyENNDistribution::wrap);
    }
}
