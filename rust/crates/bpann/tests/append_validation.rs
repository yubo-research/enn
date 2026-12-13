//! The store itself enforces append shapes and the all-or-nothing yvar rule.

use ennbo_bpann::{BpannBackend, BpannError};
use ndarray::array;
use tempfile::TempDir;

fn store_with_yvar(dir: &TempDir) -> BpannBackend {
    BpannBackend::new(
        dir.path().to_path_buf(),
        array![[0.0, 0.0], [1.0, 0.0]],
        array![[0.0], [1.0]],
        Some(array![[0.1], [0.1]]),
    )
    .unwrap()
}

#[test]
fn append_without_yvar_to_a_store_with_yvar_is_rejected() {
    let dir = TempDir::new().unwrap();
    let mut b = store_with_yvar(&dir);
    let err = b
        .append_rows(&array![[2.0, 0.0]].view(), &array![[2.0]].view(), None)
        .unwrap_err();
    assert!(matches!(err, BpannError::InvalidParameter(_)), "{err}");
    assert_eq!(b.len(), 2);
}

#[test]
fn append_with_yvar_to_a_store_without_yvar_is_rejected() {
    let dir = TempDir::new().unwrap();
    let mut b = BpannBackend::new(
        dir.path().to_path_buf(),
        array![[0.0, 0.0], [1.0, 0.0]],
        array![[0.0], [1.0]],
        None,
    )
    .unwrap();
    let yv = array![[0.1]];
    let err = b
        .append_rows(&array![[2.0, 0.0]].view(), &array![[2.0]].view(), Some(&yv.view()))
        .unwrap_err();
    assert!(matches!(err, BpannError::InvalidParameter(_)), "{err}");
    assert!(!b.has_yvar());
    assert_eq!(b.len(), 2, "a rejected append must not store x or y");
}

#[test]
fn first_append_decides_whether_the_store_has_yvar() {
    let dir = TempDir::new().unwrap();
    let mut b = BpannBackend::new_empty(dir.path().to_path_buf(), 2, 1).unwrap();
    assert!(!b.has_yvar());
    let yv = array![[0.1]];
    b.append_rows(&array![[2.0, 0.0]].view(), &array![[2.0]].view(), Some(&yv.view()))
        .unwrap();
    assert!(b.has_yvar());
    assert_eq!(b.train_rows_at(&[0]).unwrap().2.unwrap()[[0, 0]], 0.1);
}

#[test]
fn shape_errors_compare_each_array_with_its_own_expected_shape() {
    let dir = TempDir::new().unwrap();
    let mut b = store_with_yvar(&dir);
    let yv = array![[0.1], [0.1]];
    let wide_y = b
        .append_rows(
            &array![[0.0, 0.0], [1.0, 1.0]].view(),
            &array![[0.0, 0.0], [1.0, 1.0]].view(),
            Some(&yv.view()),
        )
        .unwrap_err();
    assert_eq!(
        wide_y,
        BpannError::InvalidShape { expected: vec![2, 1], got: vec![2, 2] }
    );
    let wide_x = b
        .append_rows(
            &array![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]].view(),
            &array![[0.0], [1.0]].view(),
            Some(&yv.view()),
        )
        .unwrap_err();
    assert_eq!(
        wide_x,
        BpannError::InvalidShape { expected: vec![2, 2], got: vec![2, 3] }
    );
    let short_y = b
        .append_rows(&array![[0.0, 0.0], [1.0, 1.0]].view(), &array![[0.0]].view(), Some(&yv.view()))
        .unwrap_err();
    assert_eq!(
        short_y,
        BpannError::InvalidShape { expected: vec![2, 1], got: vec![1, 1] }
    );
}
