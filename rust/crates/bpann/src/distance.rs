use std::borrow::Cow;

use ndarray::ArrayView1;

pub const SAME_POINT_D2: f64 = 1e-15;

#[derive(Clone, Debug, PartialEq)]
pub struct ScaledMetric {
    scale: Option<Vec<f64>>,
    inv_scale: Vec<f64>,
}

impl ScaledMetric {
    pub fn unscaled(num_dim: usize) -> Self {
        Self {
            scale: None,
            inv_scale: vec![1.0; num_dim],
        }
    }

    pub fn scaled(x_scale: &[f64]) -> Self {
        Self {
            scale: Some(x_scale.to_vec()),
            inv_scale: x_scale.iter().map(|&s| 1.0 / s).collect(),
        }
    }

    pub fn scale(&self) -> Option<&[f64]> {
        self.scale.as_deref()
    }

    pub fn inv_scale(&self) -> &[f64] {
        &self.inv_scale
    }

    #[inline]
    pub fn sq_dist(&self, a: &[f64], b: &[f64]) -> f64 {
        scaled_sq_l2(a, b, self.scale.as_deref())
    }

    #[inline]
    pub fn is_same_point(&self, a: &[f64], b: &[f64]) -> bool {
        self.sq_dist(a, b) <= SAME_POINT_D2
    }
}

#[inline]
fn scaled_sq_l2(a: &[f64], b: &[f64], scale: Option<&[f64]>) -> f64 {
    let mut dist = 0.0f64;
    if let Some(scale) = scale {
        for ((&ai, &bi), &s) in a.iter().zip(b.iter()).zip(scale.iter()) {
            let delta = ai / s - bi / s;
            dist += delta * delta;
        }
    } else {
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            let delta = ai - bi;
            dist += delta * delta;
        }
    }
    dist.max(0.0)
}

pub fn row_sq_l2(
    x: ArrayView1<f64>,
    y: ArrayView1<f64>,
    scale_x: bool,
    x_scale: ArrayView1<f64>,
) -> f64 {
    let a = contiguous(&x);
    let b = contiguous(&y);
    let scale = scale_x.then(|| contiguous(&x_scale));
    scaled_sq_l2(&a, &b, scale.as_deref())
}

fn contiguous<'a>(v: &'a ArrayView1<'_, f64>) -> Cow<'a, [f64]> {
    v.as_slice().map_or_else(|| Cow::Owned(v.to_vec()), Cow::Borrowed)
}

#[cfg(test)]
mod kiss_coverage_tests {
    use ndarray::array;

    #[test]
    fn row_sq_l2_divides_by_the_scale_only_when_scaling_is_on() {
        let a = array![0.0, 0.0];
        let b = array![2.0, 0.0];
        let s = array![2.0, 1.0];
        assert_eq!(super::row_sq_l2(a.view(), b.view(), false, s.view()), 4.0);
        assert_eq!(super::row_sq_l2(a.view(), b.view(), true, s.view()), 1.0);
    }
}
