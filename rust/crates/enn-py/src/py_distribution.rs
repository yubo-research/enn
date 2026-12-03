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
    if name.eq_ignore_ascii_case("censored") {
        return Likelihood::censored(lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY))
            .map_err(err);
    }
    Likelihood::from_name(name, *num_trials).map_err(err)
}

pub(crate) fn families_from_specs(specs: Option<Vec<FamilySpec>>) -> PyResult<Option<Vec<Likelihood>>> {
    specs
        .map(|v| v.iter().map(family_from_spec).collect::<PyResult<Vec<_>>>())
        .transpose()
}

pub(crate) fn spec_of(family: &Likelihood) -> FamilySpec {
    let finite = |v: f64| v.is_finite().then_some(v);
    match *family {
        Likelihood::Gaussian => ("gaussian".into(), None, None, None),
        Likelihood::Censored { lo, hi } => ("censored".into(), None, finite(lo), finite(hi)),
        Likelihood::Binomial { num_trials } => ("binomial".into(), Some(num_trials), None, None),
        Likelihood::Poisson => ("poisson".into(), None, None, None),
    }
}

fn kind_of(kind: &str) -> PyResult<Uncertainty> {
    Uncertainty::from_name(kind).map_err(err)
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

    fn latent_se<'py>(&self, py: Python<'py>, kind: &str) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        Ok(self.inner.latent_se(kind_of(kind)?).into_pyarray(py))
    }

    fn confidence_bounds<'py>(&self, py: Python<'py>, level: f64, kind: &str) -> PyResult<Bounds<'py>> {
        let (lo, hi) = self.inner.confidence_bounds(level, kind_of(kind)?).map_err(err)?;
        Ok((lo.into_pyarray(py), hi.into_pyarray(py)))
    }

    fn latent_confidence_bounds<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        kind: &str,
    ) -> PyResult<Bounds<'py>> {
        let (lo, hi) = self.inner.latent_confidence_bounds(level, kind_of(kind)?).map_err(err)?;
        Ok((lo.into_pyarray(py), hi.into_pyarray(py)))
    }

    #[pyo3(signature = (num_samples, seed, kind, clip=None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        num_samples: usize,
        seed: u64,
        kind: &str,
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
    fn specs_name_every_family_with_open_sides_as_none() {
        assert_eq!(spec_of(&Likelihood::Gaussian).0, "gaussian");
        let c = spec_of(&Likelihood::censored(0.0, f64::INFINITY).unwrap());
        assert_eq!((c.0.as_str(), c.2, c.3), ("censored", Some(0.0), None));
        assert_eq!(spec_of(&Likelihood::Binomial { num_trials: 4 }).1, Some(4));
        assert_eq!(spec_of(&Likelihood::Poisson).0, "poisson");
        let _ = (family_from_spec, families_from_specs, PyENNDistribution::wrap);
    }
}
