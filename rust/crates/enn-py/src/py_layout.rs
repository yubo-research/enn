use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction(name = "validate_enn_placement", signature = (work_dir))]
pub fn validate_enn_placement_py(work_dir: String) -> PyResult<()> {
    ennbo::EnnLayout::new(work_dir, false)
        .map(|_| ())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}
