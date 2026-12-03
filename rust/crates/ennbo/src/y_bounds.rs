use ndarray::{Array2, Array3, ArrayView2};

use crate::error::ENNError;
use crate::normal_cdf::log_ndtr;

pub fn unbounded_bounds(num_metrics: usize) -> Array2<f64> {
    let mut b = Array2::zeros((num_metrics, 2));
    for i in 0..num_metrics {
        b[[i, 0]] = f64::NEG_INFINITY;
        b[[i, 1]] = f64::INFINITY;
    }
    b
}

pub fn is_identity_bounds(bounds: &Array2<f64>) -> bool {
    bounds.nrows() == 0
        || bounds
            .rows()
            .into_iter()
            .all(|row| row[0] == f64::NEG_INFINITY && row[1] == f64::INFINITY)
}

pub fn validate_bounds(bounds: &Array2<f64>, num_metrics: usize) -> Result<(), ENNError> {
    if bounds.nrows() != num_metrics || bounds.ncols() != 2 {
        return Err(ENNError::InvalidShape {
            expected: vec![num_metrics, 2],
            got: bounds.shape().to_vec(),
        });
    }
    for i in 0..num_metrics {
        let a = bounds[[i, 0]];
        let b = bounds[[i, 1]];
        if a.is_nan() || b.is_nan() {
            return Err(ENNError::InvalidParameter(format!(
                "y_bounds[{i}] contains NaN"
            )));
        }
        if a.is_finite() && b.is_finite() && a >= b {
            return Err(ENNError::InvalidParameter(format!(
                "y_bounds[{i}]: lower bound {a} must be < upper bound {b}"
            )));
        }
        if !a.is_finite() && a != f64::NEG_INFINITY {
            return Err(ENNError::InvalidParameter(format!(
                "y_bounds[{i}]: open lower side must be -inf, got {a}"
            )));
        }
        if !b.is_finite() && b != f64::INFINITY {
            return Err(ENNError::InvalidParameter(format!(
                "y_bounds[{i}]: open upper side must be +inf, got {b}"
            )));
        }
    }
    Ok(())
}

pub fn validate_y_in_bounds(y: ArrayView2<f64>, bounds: &Array2<f64>) -> Result<(), ENNError> {
    if y.ncols() != bounds.nrows() {
        return Err(ENNError::InvalidShape {
            expected: vec![y.nrows(), bounds.nrows()],
            got: y.shape().to_vec(),
        });
    }
    for (i, row) in y.rows().into_iter().enumerate() {
        for j in 0..row.len() {
            let v = row[j];
            let a = bounds[[j, 0]];
            let b = bounds[[j, 1]];
            if !v.is_finite() {
                return Err(ENNError::InvalidParameter(format!(
                    "y[{i},{j}]={v} is not finite"
                )));
            }
            if v < a || v > b {
                return Err(ENNError::InvalidParameter(format!(
                    "y[{i},{j}]={v} is outside y_bounds [{a}, {b}]"
                )));
            }
        }
    }
    Ok(())
}

#[inline]
pub fn clip_scalar(v: f64, a: f64, b: f64) -> f64 {
    v.clamp(a, b)
}

pub fn clip_last_axis(values: &mut Array2<f64>, bounds: &Array2<f64>) {
    if is_identity_bounds(bounds) {
        return;
    }
    for mut row in values.rows_mut() {
        for j in 0..row.len() {
            row[j] = clip_scalar(row[j], bounds[[j, 0]], bounds[[j, 1]]);
        }
    }
}

pub fn clip_draws_3d(draws: &mut Array3<f64>, bounds: &Array2<f64>) {
    if is_identity_bounds(bounds) {
        return;
    }
    for mut sample in draws.axis_iter_mut(ndarray::Axis(0)) {
        for mut row in sample.rows_mut() {
            for j in 0..row.len() {
                row[j] = clip_scalar(row[j], bounds[[j, 0]], bounds[[j, 1]]);
            }
        }
    }
}

#[inline]
pub fn censored_normal_logpdf(y: f64, mu: f64, se: f64, a: f64, b: f64) -> f64 {
    if a.is_finite() && y <= a {
        return log_ndtr((a - mu) / se);
    }
    if b.is_finite() && y >= b {
        return log_ndtr((mu - b) / se);
    }
    let r = (y - mu) / se;
    -0.5 * (2.0 * std::f64::consts::PI).ln() - se.ln() - 0.5 * r * r
}

pub fn bounds_match(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    if a.shape() != b.shape() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(x, y)| {
        (x.is_nan() && y.is_nan())
            || (*x == *y)
            || (*x == f64::NEG_INFINITY && *y == f64::NEG_INFINITY)
            || (*x == f64::INFINITY && *y == f64::INFINITY)
    })
}

pub fn resolve_y_bounds(
    requested: Option<&Array2<f64>>,
    num_metrics: usize,
) -> Result<Array2<f64>, ENNError> {
    match requested {
        None => Ok(unbounded_bounds(num_metrics)),
        Some(bounds) => {
            validate_bounds(bounds, num_metrics)?;
            Ok(bounds.clone())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn closed_interval_accepts_the_bounds_and_rejects_beyond() {
        let b = array![[0.0, 1.0], [0.0, f64::INFINITY]];
        assert!(validate_y_in_bounds(array![[0.0, 0.0], [1.0, 1e9]].view(), &b).is_ok());
        let err = validate_y_in_bounds(array![[-1e-12, 0.5]].view(), &b).unwrap_err();
        assert!(err.to_string().contains("outside y_bounds"));
        assert!(validate_y_in_bounds(array![[0.5, -0.1]].view(), &b).is_err());
        assert!(validate_y_in_bounds(array![[0.5, f64::NAN]].view(), &b).is_err());
        assert!(validate_y_in_bounds(array![[0.5]].view(), &b).is_err());
    }

    #[test]
    fn strict_shape_no_broadcast() {
        let b = array![[0.0, 1.0]];
        assert!(validate_bounds(&b, 2).is_err());
        assert!(validate_bounds(&array![[1.0, 1.0]], 1).is_err());
        assert!(validate_bounds(&array![[f64::NAN, 1.0]], 1).is_err());
        assert!(validate_bounds(&array![[1.0, f64::NEG_INFINITY]], 1).is_err());
    }

    #[test]
    fn is_identity_bounds_detects_unbounded_and_bounded() {
        assert!(is_identity_bounds(&unbounded_bounds(2)));
        assert!(!is_identity_bounds(&array![[0.0, 1.0]]));
        assert!(!is_identity_bounds(&array![[0.0, f64::INFINITY]]));
    }

    #[test]
    fn clipping_respects_each_metric_and_is_identity_when_unbounded() {
        let bounds = array![[0.0, 1.0], [0.0, f64::INFINITY]];
        let mut vals = array![[-0.2, -3.0], [1.7, 3.0]];
        clip_last_axis(&mut vals, &bounds);
        assert_eq!(vals, array![[0.0, 0.0], [1.0, 3.0]]);
        let mut draws = Array3::from_elem((2, 1, 2), -1.0);
        clip_draws_3d(&mut draws, &bounds);
        assert!(draws.iter().all(|&v| v == 0.0));
        let mut same = array![[9.0, -1.0]];
        clip_last_axis(&mut same, &unbounded_bounds(2));
        assert_eq!(same, array![[9.0, -1.0]]);
    }

    #[test]
    fn censored_logpdf_is_gaussian_inside_and_a_mass_on_the_bound() {
        let gauss = censored_normal_logpdf(0.5, 0.2, 0.3, 0.0, 1.0);
        let want = -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.3f64.ln() - 0.5;
        assert!((gauss - want).abs() < 1e-14);
        let at_zero = censored_normal_logpdf(0.0, 0.3, 0.3, 0.0, f64::INFINITY);
        assert!((at_zero - crate::normal_cdf::ndtr(-1.0).ln()).abs() < 1e-14);
        let at_one = censored_normal_logpdf(1.0, 0.7, 0.3, 0.0, 1.0);
        assert!((at_one - at_zero).abs() < 1e-14);
        assert!(censored_normal_logpdf(0.0, 30.0, 1.0, 0.0, 1.0).is_finite());
        assert_eq!(
            censored_normal_logpdf(0.0, 0.3, 0.3, f64::NEG_INFINITY, f64::INFINITY),
            censored_normal_logpdf(0.0, 0.3, 0.3, -1.0, 1.0)
        );
    }

    #[test]
    fn bounds_match_and_resolve() {
        let b = array![[0.0, f64::INFINITY]];
        assert!(bounds_match(&b, &resolve_y_bounds(Some(&b), 1).unwrap()));
        assert!(!bounds_match(&b, &array![[0.0, 1.0]]));
        assert!(!bounds_match(&b, &unbounded_bounds(2)));
        assert!(is_identity_bounds(&resolve_y_bounds(None, 3).unwrap()));
        assert!(resolve_y_bounds(Some(&b), 2).is_err());
    }
}
