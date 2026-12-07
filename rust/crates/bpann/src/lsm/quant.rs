pub(crate) const Q_MAX: f64 = 32767.0;
const INV_Q_MAX: f64 = 1.0 / Q_MAX;

#[inline]
pub(crate) fn half_to_f32_ceil(half: f64) -> f32 {
    if !half.is_finite() || half <= 0.0 {
        return half as f32;
    }
    let f = half as f32;
    if f64::from(f) < half {
        f.next_up()
    } else {
        f
    }
}

#[inline]
pub(crate) fn inv_step(half: f64) -> f64 {
    if half.is_finite() && half > 0.0 {
        Q_MAX / half
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn quantize_scaled(x: f64, center: f64, inv_step: f64) -> i16 {
    if inv_step > 0.0 {
        round_clamp((x - center) * inv_step)
    } else {
        0
    }
}

#[inline]
pub(crate) fn step(half: f64) -> f64 {
    half * INV_Q_MAX
}

pub(crate) const ERR_SLACK: f64 = 1.0 + 1e-9;

#[inline]
pub(crate) fn leaf_dist_err(sum_sq_steps: f64) -> f64 {
    0.5 * sum_sq_steps.sqrt() * ERR_SLACK
}

#[inline]
pub(crate) fn dequantize(center: f64, step: f64, q: i16) -> f64 {
    center + f64::from(q) * step
}

#[inline]
fn round_clamp(v: f64) -> i16 {
    let v = v.clamp(-4.0 * Q_MAX, 4.0 * Q_MAX);
    let t = v as i32;
    let f = v - f64::from(t);
    let r = t + i32::from(f >= 0.5) - i32::from(f <= -0.5);
    r.clamp(-(Q_MAX as i32), Q_MAX as i32) as i16
}

#[cfg(test)]
mod tests {
    use super::{round_clamp, Q_MAX};

    #[test]
    fn quantize_matches_round_then_clamp_bit_for_bit() {
        let reference = |v: f64| v.round().clamp(-Q_MAX, Q_MAX) as i16;
        let mut vals = vec![0.5, -0.5, 1.5, -2.5, 0.499_999_999_999_999_94, -0.499_999_999_999_999_94, 32_766.5, 32_767.4, 32_767.5, -32_767.5, 1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -0.0];
        let mut state = 1u64;
        for _ in 0..200_000 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            vals.push((u - 0.5) * 2.0 * 33_000.0);
            vals.push(((u - 0.5) * 66_000.0).round() + 0.5);
        }
        for v in vals {
            assert_eq!(round_clamp(v), reference(v), "v = {v:e}");
        }
    }
}
