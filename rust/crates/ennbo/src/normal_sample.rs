use ndarray::{Array2, ArrayD};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::error::ENNError;
use crate::ndtri::ndtri;
use crate::y_bounds::{clip_scalar, is_identity_bounds, validate_bounds};

pub fn z_crit(level: f64) -> Result<f64, ENNError> {
    if !(0.0 < level && level < 1.0) {
        return Err(ENNError::InvalidParameter(format!(
            "level must be in (0, 1), got {level}"
        )));
    }
    Ok(ndtri(0.5 * (1.0 + level)))
}

fn normals(shape_len: usize, seed: u64, clip: Option<f64>) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..shape_len)
        .map(|_| {
            let u1 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.random::<f64>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            match clip {
                Some(c) => z.clamp(-c, c),
                None => z,
            }
        })
        .collect()
}

struct MetricBounds<'a> {
    bounds: Option<&'a Array2<f64>>,
}

impl<'a> MetricBounds<'a> {
    fn new(y_bounds: Option<&'a Array2<f64>>, mu: &ArrayD<f64>) -> Result<Self, ENNError> {
        let Some(bounds) = y_bounds.filter(|b| !is_identity_bounds(b)) else {
            return Ok(Self { bounds: None });
        };
        let Some(&num_metrics) = mu.shape().last() else {
            return Err(ENNError::InvalidParameter(
                "mu must have a metric axis to apply y_bounds".into(),
            ));
        };
        validate_bounds(bounds, num_metrics)?;
        Ok(Self {
            bounds: Some(bounds),
        })
    }

    #[inline]
    fn clip(&self, flat_index: usize, value: f64) -> f64 {
        match self.bounds {
            None => value,
            Some(b) => {
                let j = flat_index % b.nrows();
                clip_scalar(value, b[[j, 0]], b[[j, 1]])
            }
        }
    }
}

pub fn sample_normal(
    mu: &ArrayD<f64>,
    se: &ArrayD<f64>,
    y_bounds: Option<&Array2<f64>>,
    num_samples: usize,
    seed: u64,
    clip: Option<f64>,
) -> Result<ArrayD<f64>, ENNError> {
    let metric_bounds = MetricBounds::new(y_bounds, mu)?;
    let eps = normals(se.len() * num_samples, seed, clip);
    let mut out_shape = se.shape().to_vec();
    out_shape.push(num_samples);
    let mut out = vec![0.0; eps.len()];
    for (i, (&m, &s)) in mu.iter().zip(se.iter()).enumerate() {
        for s_i in 0..num_samples {
            let flat = i * num_samples + s_i;
            out[flat] = metric_bounds.clip(i, m + s * eps[flat]);
        }
    }
    Ok(ArrayD::from_shape_vec(out_shape, out).expect("shape"))
}

pub fn confidence_interval(
    mu: &ArrayD<f64>,
    se: &ArrayD<f64>,
    y_bounds: Option<&Array2<f64>>,
    level: f64,
) -> Result<(ArrayD<f64>, ArrayD<f64>), ENNError> {
    let z = z_crit(level)?;
    let metric_bounds = MetricBounds::new(y_bounds, mu)?;
    let (mut lo, mut hi) = (Vec::with_capacity(mu.len()), Vec::with_capacity(mu.len()));
    for (i, (&m, &s)) in mu.iter().zip(se.iter()).enumerate() {
        lo.push(metric_bounds.clip(i, m - z * s));
        hi.push(metric_bounds.clip(i, m + z * s));
    }
    Ok((
        ArrayD::from_shape_vec(mu.shape(), lo).expect("shape"),
        ArrayD::from_shape_vec(mu.shape(), hi).expect("shape"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, IxDyn};

    fn dyn2(rows: Vec<f64>, cols: usize) -> ArrayD<f64> {
        ArrayD::from_shape_vec(IxDyn(&[rows.len() / cols, cols]), rows).unwrap()
    }

    #[test]
    fn z_crit_matches_known_quantiles_and_rejects_bad_levels() {
        assert!((z_crit(0.95).unwrap() - 1.959_963_984_540_054).abs() < 1e-12);
        assert!((z_crit(0.5).unwrap() - 0.674_489_750_196_081_7).abs() < 1e-12);
        assert!(z_crit(0.0).is_err() && z_crit(1.0).is_err());
    }

    #[test]
    fn interval_is_clipped_per_metric_and_mu_lies_inside() {
        let bounds = array![[0.0, 1.0], [0.0, f64::INFINITY]];
        let mu = dyn2(vec![0.05, 0.1, 0.95, 5.0], 2);
        let se = dyn2(vec![0.1, 0.5, 0.1, 1.0], 2);
        let (lo, hi) = confidence_interval(&mu, &se, Some(&bounds), 0.95).unwrap();
        assert_eq!(lo[[0, 0]], 0.0);
        assert_eq!(lo[[0, 1]], 0.0);
        assert_eq!(hi[[1, 0]], 1.0);
        assert!((hi[[1, 1]] - (5.0 + z_crit(0.95).unwrap())).abs() < 1e-12);
        for (i, (&m, (&l, &h))) in mu.iter().zip(lo.iter().zip(hi.iter())).enumerate() {
            assert!(l <= m && m <= h, "{i}: {l} {m} {h}");
        }
    }

    #[test]
    fn samples_are_clipped_and_mass_on_the_bound_matches_the_latent_tail() {
        let bounds = array![[0.0, f64::INFINITY]];
        let mu = dyn2(vec![0.0], 1);
        let se = dyn2(vec![1.0], 1);
        let draws = sample_normal(&mu, &se, Some(&bounds), 20_000, 3, None).unwrap();
        assert_eq!(draws.shape(), &[1, 1, 20_000]);
        assert!(draws.iter().all(|&v| v >= 0.0));
        let at_zero = draws.iter().filter(|&&v| v == 0.0).count() as f64 / 20_000.0;
        assert!((at_zero - 0.5).abs() < 0.02, "{at_zero}");
    }

    #[test]
    fn mismatched_bounds_are_rejected_and_identity_bounds_are_free() {
        let mu = dyn2(vec![1.0, 2.0], 2);
        let se = dyn2(vec![0.1, 0.1], 2);
        assert!(confidence_interval(&mu, &se, Some(&array![[0.0, 1.0]]), 0.9).is_err());
        let id = crate::y_bounds::unbounded_bounds(2);
        let (lo, _) = confidence_interval(&mu, &se, Some(&id), 0.9).unwrap();
        let (lo_none, _) = confidence_interval(&mu, &se, None, 0.9).unwrap();
        assert_eq!(lo, lo_none);
    }

    #[test]
    fn invalid_bounds_return_errors_instead_of_panicking() {
        let mu = dyn2(vec![0.5], 1);
        let se = dyn2(vec![0.3], 1);
        for bad in [
            array![[1.0, 0.0]],
            array![[f64::NAN, 1.0]],
            array![[0.5, 0.5]],
            array![[f64::INFINITY, f64::INFINITY]],
        ] {
            assert!(sample_normal(&mu, &se, Some(&bad), 4, 0, None).is_err(), "{bad:?}");
            assert!(confidence_interval(&mu, &se, Some(&bad), 0.9).is_err(), "{bad:?}");
        }
    }
}
