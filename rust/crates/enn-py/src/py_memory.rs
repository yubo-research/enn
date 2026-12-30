use pyo3::prelude::*;

#[pyfunction(name = "set_memory_limit", signature = (bytes))]
pub fn set_memory_limit_py(bytes: Option<usize>) -> PyResult<()> {
    ennbo::memory::set_memory_limit(bytes).map_err(|e| crate::py_args::enn_err(e.into()))
}

#[pyfunction(name = "memory_limit")]
pub fn memory_limit_py() -> usize {
    ennbo::memory::memory_limit()
}

#[pyfunction(name = "memory_in_use")]
pub fn memory_in_use_py() -> usize {
    ennbo::memory::memory_in_use()
}
