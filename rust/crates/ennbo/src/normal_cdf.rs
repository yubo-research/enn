use std::f64::consts::{FRAC_1_SQRT_2, PI};

const SERIES_LIMIT: f64 = 2.5;
const SERIES_TERMS: usize = 200;
const FRACTION_TERMS: usize = 200;

fn erf_series(z: f64) -> f64 {
    let z2 = z * z;
    let mut term = z;
    let mut sum = z;
    for n in 1..SERIES_TERMS {
        term *= 2.0 * z2 / (2 * n + 1) as f64;
        sum += term;
        if term.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    2.0 / PI.sqrt() * (-z2).exp() * sum
}

fn log_erfc_fraction(z: f64) -> f64 {
    let mut tail = z;
    for k in (1..=FRACTION_TERMS).rev() {
        tail = z + (0.5 * k as f64) / tail;
    }
    -z * z - 0.5 * PI.ln() - tail.ln()
}

pub fn log_ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let z = -x * FRAC_1_SQRT_2;
    if z > SERIES_LIMIT {
        return log_erfc_fraction(z) - std::f64::consts::LN_2;
    }
    if z < -SERIES_LIMIT {
        return (-log_erfc_fraction(-z).exp() * 0.5).ln_1p();
    }
    (0.5 * (1.0 - erf_series(z))).ln()
}

pub fn ndtr(x: f64) -> f64 {
    log_ndtr(x).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close_rel(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(f64::MIN_POSITIVE),
            "got {got} want {want}"
        );
    }

    #[test]
    fn ndtr_matches_reference_values() {
        close_rel(ndtr(0.0), 0.5, 1e-15);
        close_rel(ndtr(1.959_963_984_540_054), 0.975, 1e-14);
        close_rel(ndtr(-3.0), 1.349_898_031_630_094_6e-3, 1e-11);
        close_rel(ndtr(-1.0), 0.158_655_253_931_457_05, 1e-14);
        close_rel(ndtr(2.0), 0.977_249_868_051_820_8, 1e-14);
        close_rel(ndtr(-5.0), 2.866_515_718_791_939e-7, 1e-13);
        close_rel(ndtr(-10.0), 7.619_853_024_160_527e-24, 1e-13);
        close_rel(ndtr(6.0), 0.999_999_999_013_412_3, 1e-15);
    }

    #[test]
    fn log_ndtr_is_finite_and_monotone_in_the_far_tail() {
        close_rel(log_ndtr(-30.0), -454.321_243_956_343_27, 1e-12);
        let mut prev = f64::NEG_INFINITY;
        for i in -400..=80 {
            let x = i as f64 * 0.1;
            let v = log_ndtr(x);
            assert!(v.is_finite() && v <= 0.0 && v > prev, "x={x} v={v}");
            prev = v;
        }
        assert_eq!(log_ndtr(40.0), 0.0);
    }

    #[test]
    fn ndtr_inverts_ndtri() {
        for p in [1e-12, 1e-6, 0.01, 0.2, 0.5, 0.8, 0.99, 1.0 - 1e-9] {
            let x = crate::ndtri::ndtri(p);
            close_rel(ndtr(x), p, 1e-11);
        }
    }

    #[test]
    fn series_and_fraction_agree_at_the_switch() {
        let z = SERIES_LIMIT;
        let via_series = (1.0 - erf_series(z)).ln();
        let via_fraction = log_erfc_fraction(z);
        assert!(
            (via_series - via_fraction).abs() < 1e-11,
            "{via_series} vs {via_fraction}"
        );
    }
}
