use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum ENNError {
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
    #[error("Not enough observations: got {0}, need at least {1}")]
    NotEnoughObservations(usize, usize),
    #[error("Shape error: {0}")]
    ShapeError(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("Internal error: {0}")]
    Internal(String),
}

impl From<ndarray::ShapeError> for ENNError {
    fn from(e: ndarray::ShapeError) -> Self {
        ENNError::ShapeError(e.to_string())
    }
}

impl From<std::io::Error> for ENNError {
    fn from(e: std::io::Error) -> Self {
        ENNError::Io(e.to_string())
    }
}

impl ENNError {
    pub fn io(context: impl std::fmt::Display, e: impl std::fmt::Display) -> Self {
        ENNError::Io(format!("{context}: {e}"))
    }
}

impl From<ennbo_bpann::BpannError> for ENNError {
    fn from(e: ennbo_bpann::BpannError) -> Self {
        match e {
            ennbo_bpann::BpannError::InvalidShape { expected, got } => {
                ENNError::InvalidShape { expected, got }
            }
            ennbo_bpann::BpannError::InvalidParameter(s) => ENNError::InvalidParameter(s),
            ennbo_bpann::BpannError::WorkDirMismatch(s) => ENNError::WorkDirMismatch(s),
            ennbo_bpann::BpannError::MemoryLimit(s) => ENNError::MemoryLimit(s),
            ennbo_bpann::BpannError::Io(s) => ENNError::Io(s),
        }
    }
}

pub const EPS_VAR: f64 = 1e-9;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_enn_error_display() {
        let err = ENNError::InvalidShape {
            expected: vec![10, 5],
            got: vec![8, 5],
        };
        assert!(err.to_string().contains("Invalid shape"));

        let err = ENNError::InvalidParameter("bad param".to_string());
        assert!(err.to_string().contains("Invalid parameter"));

        let err = ENNError::NotEnoughObservations(5, 10);
        assert!(err.to_string().contains("Not enough observations"));

        let err = ENNError::ShapeError("bad shape".to_string());
        assert!(err.to_string().contains("Shape error"));
    }

    #[test]
    fn bpann_io_errors_stay_io_errors() {
        let io = ENNError::from(ennbo_bpann::BpannError::Io("disk full".into()));
        assert_eq!(io, ENNError::Io("disk full".into()));
        assert!(ENNError::Internal("lock".into()).to_string().starts_with("Internal error"));
    }

    #[test]
    fn test_enn_error_from_shape_error() {
        let shape_err = ndarray::Array2::from_shape_vec((2, 2), vec![1.0]).expect_err("shape err");
        let enn_err: ENNError = shape_err.into();
        assert!(matches!(enn_err, ENNError::ShapeError(_)));
    }

    #[test]
    fn test_eps_var_constant() {
        assert_eq!(EPS_VAR, 1e-9);
    }
}
