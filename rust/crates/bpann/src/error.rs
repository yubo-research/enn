use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum BpannError {
    #[error("Invalid shape: expected {expected:?}, got {got:?}")]
    InvalidShape {
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("Invalid work_dir: {0}")]
    WorkDirMismatch(String),
    #[error("Memory limit reached: {0}")]
    MemoryLimit(String),
    #[error("I/O error: {0}")]
    Io(String),
}

impl From<ndarray::ShapeError> for BpannError {
    fn from(e: ndarray::ShapeError) -> Self {
        BpannError::InvalidParameter(e.to_string())
    }
}

pub fn io_err(e: std::io::Error) -> BpannError {
    BpannError::Io(e.to_string())
}

pub fn io_err_at(path: &std::path::Path, e: impl std::fmt::Display) -> BpannError {
    BpannError::Io(format!("{}: {e}", path.display()))
}
