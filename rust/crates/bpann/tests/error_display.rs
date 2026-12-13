use ennbo_bpann::BpannError;
use ndarray::Array2;

#[test]
fn invalid_parameter_and_shape_display() {
    let err = BpannError::InvalidParameter("bad".into());
    assert!(err.to_string().contains("bad"));
    let err = BpannError::InvalidShape {
        expected: vec![1, 2],
        got: vec![3, 4],
    };
    assert!(err.to_string().contains("1"));
}

#[test]
fn from_shape_error_maps_to_invalid_parameter() {
    let shape_err = Array2::<f64>::zeros((2, 2))
        .into_shape_with_order((1, 5))
        .unwrap_err();
    let mapped = BpannError::from(shape_err);
    assert!(matches!(mapped, BpannError::InvalidParameter(_)));
}

#[test]
fn filesystem_failure_is_an_io_error_naming_the_path() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::TempDir::new().unwrap();
    let ro = dir.path().join("ro");
    std::fs::create_dir(&ro).unwrap();
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o500)).unwrap();
    let work_dir = ro.join("store");
    let result = ennbo_bpann::BpannBackend::new_empty(work_dir.clone(), 2, 1);
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o700)).unwrap();
    match result {
        Err(BpannError::Io(msg)) => assert!(msg.contains(work_dir.to_str().unwrap()), "{msg}"),
        Err(other) => panic!("expected Io, got {other}"),
        Ok(_) => panic!("expected Io error under a read-only directory"),
    }
    let io = ennbo_bpann::error::io_err(std::io::Error::other("disk full"));
    assert_eq!(io.to_string(), "I/O error: disk full");
}
