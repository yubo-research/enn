use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, PI};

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

const CENTRAL_LIMIT: f64 = 0.674_489_75;
const RATIONAL_LIMIT: f64 = 5.656_854_249_492_381;
const CODY_A: [f64; 5] = [
    2.235_252_035_460_683_9,
    161.028_231_068_555_88,
    1_067.689_485_460_371,
    18_154.981_253_343_56,
    0.065_682_337_918_207_45,
];
const CODY_B: [f64; 4] = [47.202_581_904_688_24, 976.098_551_737_776_7, 10_260.932_208_618_978, 45_507.789_335_026_73];
const CODY_C: [f64; 9] = [
    0.398_941_512_088_134_66,
    8.883_149_794_388_376,
    93.506_656_132_177_86,
    597.270_276_394_800_3,
    2_494.537_585_290_372_6,
    6_848.190_450_536_283,
    11_602.651_437_647_35,
    9_842.714_838_383_978,
    1.076_557_677_372_019_2e-8,
];
const CODY_D: [f64; 8] = [
    22.266_688_044_328_116,
    235.387_901_782_625,
    1_519.377_599_407_554_8,
    6_485.558_298_266_761,
    18_615.571_640_885_1,
    34_900.952_721_145_98,
    38_912.003_286_093_27,
    19_685.429_676_859_99,
];
const CODY_P: [f64; 6] = [
    0.215_898_534_057_957,
    0.127_401_161_160_247_36,
    0.022_235_277_870_649_807,
    0.001_421_619_193_227_893_5,
    2.911_287_495_116_879_2e-5,
    0.023_073_441_764_940_173,
];
const CODY_Q: [f64; 5] = [
    1.284_260_096_144_911,
    0.468_238_212_480_865_1,
    0.065_988_137_868_928_55,
    0.003_782_396_332_027_582_4,
    7.297_515_550_839_662e-5,
];

fn upper_tail(y: f64) -> f64 {
    let ratio = if y <= RATIONAL_LIMIT {
        let (mut num, mut den) = (CODY_C[8] * y, y);
        for i in 0..7 {
            num = (num + CODY_C[i]) * y;
            den = (den + CODY_D[i]) * y;
        }
        (num + CODY_C[7]) / (den + CODY_D[7])
    } else {
        let inv = 1.0 / (y * y);
        let (mut num, mut den) = (CODY_P[5] * inv, inv);
        for i in 0..4 {
            num = (num + CODY_P[i]) * inv;
            den = (den + CODY_Q[i]) * inv;
        }
        (0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2 - inv * (num + CODY_P[4]) / (den + CODY_Q[4])) / y
    };
    (-0.5 * y * y).exp() * ratio
}

pub fn ndtr(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y <= CENTRAL_LIMIT {
        let sq = x * x;
        let (mut num, mut den) = (CODY_A[4] * sq, sq);
        for i in 0..3 {
            num = (num + CODY_A[i]) * sq;
            den = (den + CODY_B[i]) * sq;
        }
        return 0.5 + x * (num + CODY_A[3]) / (den + CODY_B[3]);
    }
    let tail = upper_tail(y);
    if x > 0.0 {
        1.0 - tail
    } else {
        tail
    }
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
    fn ndtr_agrees_with_log_ndtr_across_all_three_branches() {
        for i in -370..=80 {
            let x = i as f64 * 0.1;
            close_rel(ndtr(x), log_ndtr(x).exp(), 1e-12);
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
