use std::borrow::Cow;

use ndarray::ArrayView1;

pub const SAME_POINT_D2: f64 = 1e-15;
pub const HEAVY_DIMS: usize = 8;
const PREFIX_REJECT_SLACK: f64 = 1.0 + 1e-9;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct HeavyDims(Vec<usize>);

impl HeavyDims {
    pub fn new(inv_scale: &[f64]) -> Self {
        if inv_scale.len() < 2 * HEAVY_DIMS {
            return Self(Vec::new());
        }
        let mut order: Vec<usize> = (0..inv_scale.len()).collect();
        order.sort_by(|&a, &b| inv_scale[b].total_cmp(&inv_scale[a]).then(a.cmp(&b)));
        order.truncate(HEAVY_DIMS);
        Self(order)
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    #[inline]
    pub fn exceeds(&self, limit: f64, mut term: impl FnMut(usize) -> f64) -> bool {
        if self.0.is_empty() || !limit.is_finite() {
            return false;
        }
        let partial: f64 = self.0.iter().map(|&j| term(j)).sum();
        partial > limit * PREFIX_REJECT_SLACK
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScaledMetric {
    scale: Option<Vec<f64>>,
    inv_scale: Vec<f64>,
    heavy: HeavyDims,
}

impl ScaledMetric {
    pub fn unscaled(num_dim: usize) -> Self {
        let inv_scale = vec![1.0; num_dim];
        Self {
            scale: None,
            heavy: HeavyDims::new(&inv_scale),
            inv_scale,
        }
    }

    pub fn scaled(x_scale: &[f64]) -> Self {
        let inv_scale: Vec<f64> = x_scale.iter().map(|&s| 1.0 / s).collect();
        Self {
            scale: Some(x_scale.to_vec()),
            heavy: HeavyDims::new(&inv_scale),
            inv_scale,
        }
    }

    pub fn heavy_dims(&self) -> &HeavyDims {
        &self.heavy
    }

    #[inline]
    pub fn sq_dist_within(&self, a: &[f64], b: &[f64], limit: f64) -> Option<f64> {
        let term = |j: usize| {
            let delta = match self.scale.as_deref() {
                Some(s) => a[j] / s[j] - b[j] / s[j],
                None => a[j] - b[j],
            };
            delta * delta
        };
        if self.heavy.exceeds(limit, term) {
            return None;
        }
        Some(self.sq_dist(a, b)).filter(|&d| d <= limit)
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

    fn lcg(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn heavy_dims_need_twice_their_count_and_pick_the_largest_weights() {
        assert!(super::HeavyDims::new(&[1.0; 2 * super::HEAVY_DIMS - 1]).dims().is_empty());
        let mut inv = vec![0.01; 40];
        for (rank, j) in [7usize, 3, 31, 12, 0, 25, 19, 38].into_iter().enumerate() {
            inv[j] = 100.0 - rank as f64;
        }
        assert_eq!(super::HeavyDims::new(&inv).dims(), &[7, 3, 31, 12, 0, 25, 19, 38]);
    }

    #[test]
    fn sq_dist_within_agrees_with_the_full_distance_at_every_limit() {
        let mut st = 42u64;
        let d = 100;
        let scale: Vec<f64> = (0..d).map(|j| if j % 17 == 0 { 0.05 } else { 30.0 }).collect();
        for metric in [super::ScaledMetric::scaled(&scale), super::ScaledMetric::unscaled(d)] {
            for _ in 0..500 {
                let a: Vec<f64> = (0..d).map(|_| lcg(&mut st)).collect();
                let b: Vec<f64> = (0..d).map(|_| lcg(&mut st)).collect();
                let full = metric.sq_dist(&a, &b);
                for limit in [full * 0.5, full * (1.0 - 1e-12), full, full * 2.0, f64::INFINITY] {
                    let want = (full <= limit).then_some(full);
                    assert_eq!(metric.sq_dist_within(&a, &b, limit), want, "limit {limit} full {full}");
                }
            }
        }
    }
}
