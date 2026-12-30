use pyo3::prelude::*;

#[pyfunction(name = "validate_enn_placement", signature = (work_dir))]
pub fn validate_enn_placement_py(work_dir: String) -> PyResult<()> {
    ennbo::EnnLayout::new(work_dir, false)
        .map(|_| ())
        .map_err(crate::py_args::enn_err)
}

pub(crate) fn placement_of(backing_store: &str, work_dir: Option<&str>) -> PyResult<ennbo::Placement> {
    ennbo::Placement::new(backing_store, work_dir.map(Into::into)).map_err(|e| crate::py_args::enn_err(e.into()))
}

#[pyfunction(name = "needs_work_dir", signature = (backing_store))]
pub fn needs_work_dir_py(backing_store: &str) -> PyResult<bool> {
    ennbo::Placement::needs_work_dir(backing_store).map_err(|e| crate::py_args::enn_err(e.into()))
}
