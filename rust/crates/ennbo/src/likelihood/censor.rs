use ndarray::Array3;

use super::family::Likelihood;
use super::latent::{LatentMode, LatentPrior, MAX_NEWTON_ITERS, MAX_NEWTON_STEP, NEWTON_TOL};
use crate::normal_cdf::log_ndtr;

const MIN_BACKTRACK: f64 = 1.0 / 1024.0;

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CensoredTerm {
    pub log_lik: f64,
    pub grad: f64,
    pub curvature: f64,
}

pub fn is_on_bound(y: f64, lo: f64, hi: f64) -> bool {
    (lo.is_finite() && y <= lo) || (hi.is_finite() && y >= hi)
}

pub fn censored_term(y: f64, w: f64, f: f64, lo: f64, hi: f64) -> CensoredTerm {
    if !is_on_bound(y, lo, hi) {
        let r = y - f;
        return CensoredTerm { log_lik: -0.5 * w * r * r, grad: w * r, curvature: w };
    }
    let sw = w.sqrt();
    let (z, sign) = if lo.is_finite() && y <= lo { ((lo - f) * sw, -1.0) } else { ((f - hi) * sw, 1.0) };
    let log_cdf = log_ndtr(z);
    let mills = (-0.5 * z * z - 0.5 * (2.0 * std::f64::consts::PI).ln() - log_cdf).exp();
    CensoredTerm {
        log_lik: log_cdf,
        grad: sign * sw * mills,
        curvature: w * mills * (mills + z),
    }
}

fn prior_term(prior: &LatentPrior, f: f64) -> (f64, f64, f64) {
    let d = f - prior.centre;
    (
        -0.5 * prior.precision * d * d,
        -prior.precision * d,
        prior.precision,
    )
}

fn objective(
    ys: &[f64],
    ws: &[f64],
    f: f64,
    (lo, hi): (f64, f64),
    prior: &LatentPrior,
) -> (f64, f64, f64) {
    ys.iter()
        .zip(ws)
        .fold(prior_term(prior, f), |(v, g, h), (&y, &w)| {
            let t = censored_term(y, w, f, lo, hi);
            (v + t.log_lik, g + t.grad, h + t.curvature)
        })
}

pub fn solve_censored(
    ys: &[f64],
    ws: &[f64],
    bounds: (f64, f64),
    prior: LatentPrior,
    f_init: f64,
) -> LatentMode {
    let prior = &prior;
    let mut f = f_init;
    let mut iters = MAX_NEWTON_ITERS;
    for it in 1..=MAX_NEWTON_ITERS {
        let (v, g, h) = objective(ys, ws, f, bounds, prior);
        let step = (g / h).clamp(-MAX_NEWTON_STEP, MAX_NEWTON_STEP);
        let mut t = 1.0;
        while t > MIN_BACKTRACK && objective(ys, ws, f + t * step, bounds, prior).0 < v {
            t *= 0.5;
        }
        f += t * step;
        if (t * step).abs() < NEWTON_TOL {
            iters = it;
            break;
        }
    }
    let h = objective(ys, ws, f, bounds, prior).2;
    LatentMode {
        f,
        s: 1.0 / h.sqrt(),
        iters,
    }
}

pub fn latent_draws_to_natural(draws: &mut Array3<f64>, families: &[Likelihood]) {
    if families.iter().all(|f| *f == Likelihood::Gaussian) {
        return;
    }
    for mut sample in draws.axis_iter_mut(ndarray::Axis(0)) {
        for mut row in sample.rows_mut() {
            for (v, fam) in row.iter_mut().zip(families) {
                *v = fam.mean(*v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    }

    const YS: [f64; 5] = [0.2, 1.0, 1.0, 0.0, 0.7];
    const WS: [f64; 5] = [3.0, 0.5, 2.0, 1.0, 0.8];

    #[test]
    fn censored_term_derivatives_match_finite_differences() {
        for (y, f) in [(0.4, 0.3), (1.0, 0.8), (1.0, 3.0), (0.0, 0.1), (0.0, -2.0), (1.0, -6.0)] {
            let (t, h) = (censored_term(y, 1.7, f, 0.0, 1.0), 1e-5);
            let up = censored_term(y, 1.7, f + h, 0.0, 1.0);
            let dn = censored_term(y, 1.7, f - h, 0.0, 1.0);
            assert!((t.grad - (up.log_lik - dn.log_lik) / (2.0 * h)).abs() < 1e-6, "grad at {y} {f}");
            assert!((t.curvature + (up.grad - dn.grad) / (2.0 * h)).abs() < 1e-6, "curv at {y} {f}");
            assert!(t.curvature > 0.0 && t.curvature <= 1.7 + 1e-12);
        }
    }

    #[test]
    fn without_values_on_a_bound_the_mode_is_the_weighted_mean() {
        let (ys, ws, tau) = ([0.2, 0.5, 0.9], [3.0, 0.5, 2.0], 0.3);
        let w_sum: f64 = ws.iter().sum();
        let want = ys.iter().zip(&ws).map(|(y, w)| y * w).sum::<f64>() / (tau + w_sum);
        let mode = solve_censored(
            &ys,
            &ws,
            (0.0, 1.0),
            LatentPrior {
                precision: tau,
                centre: 0.0,
            },
            0.0,
        );
        assert!((mode.f - want).abs() < 1e-12);
        assert!((mode.s - 1.0 / (tau + w_sum).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn the_mode_maximizes_the_censored_objective() {
        let prior = LatentPrior {
            precision: 0.1,
            centre: 0.0,
        };
        let mode = solve_censored(&YS, &WS, (0.0, 1.0), prior, 0.5);
        let obj = |f: f64| objective(&YS, &WS, f, (0.0, 1.0), &prior).0;
        let best = (0..40_001).map(|i| -2.0 + 4.0 * f64::from(i) / 40_000.0).fold(0.5, |b, f| if obj(f) > obj(b) { f } else { b });
        assert!((mode.f - best).abs() < 2e-4, "{} vs {best}", mode.f);
        let mean = YS.iter().zip(&WS).map(|(y, w)| y * w).sum::<f64>() / (0.1 + WS.iter().sum::<f64>());
        assert!(mode.f > mean, "more mass on hi than on lo must pull the mode up");
    }

    #[test]
    fn all_values_on_the_upper_bound_give_a_finite_mode_beyond_it() {
        let prior = LatentPrior {
            precision: crate::params::MIN_PRIOR_PRECISION,
            centre: 0.5,
        };
        let mode = solve_censored(&[1.0; 20], &[2.0; 20], (0.0, 1.0), prior, 1.0);
        assert!(mode.f.is_finite() && mode.s.is_finite() && mode.s > 0.0);
        let p_hi = censored_normal_logpdf(1.0, mode.f, (mode.s * mode.s + 0.5).sqrt(), 0.0, 1.0).exp();
        assert!(mode.f > 1.0 && p_hi > 0.8, "{mode:?} gives P(hi) = {p_hi}");
        let lower = solve_censored(&[0.0; 3], &[2.0; 3], (0.0, f64::INFINITY), prior, 0.0);
        assert!(lower.f < -1.0 && lower.s.is_finite(), "{lower:?}");
    }

    #[test]
    fn shifting_values_and_bounds_shifts_the_mode_by_the_same_amount() {
        let ws = [2.0, 1.0, 0.5, 3.0];
        for ys in [
            [0.0; 4],
            [1.0; 4],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.3, 1.0, 0.0],
        ] {
            let prior = LatentPrior {
                precision: crate::params::MIN_PRIOR_PRECISION,
                centre: 0.5,
            };
            let base = solve_censored(&ys, &ws, (0.0, 1.0), prior, 0.5);
            for c in [-1000.0, -3.0, 10.0, 1000.0] {
                let shifted: Vec<f64> = ys.iter().map(|y| y + c).collect();
                let moved = LatentPrior {
                    centre: prior.centre + c,
                    ..prior
                };
                let mode = solve_censored(&shifted, &ws, (c, c + 1.0), moved, 0.5 + c);
                assert!(
                    (mode.f - c - base.f).abs() < 1e-6,
                    "ys={ys:?} c={c}: {} vs {}",
                    mode.f - c,
                    base.f
                );
                assert!(
                    (mode.s / base.s - 1.0).abs() < 1e-6,
                    "ys={ys:?} c={c}: se {} vs {}",
                    mode.s,
                    base.s
                );
                assert!(
                    mode.iters < MAX_NEWTON_ITERS,
                    "ys={ys:?} c={c}: Newton did not converge"
                );
            }
        }
    }

    #[test]
    fn draws_are_clipped_or_inverse_linked_per_metric() {
        let fams = [
            Likelihood::Gaussian,
            Likelihood::censored(0.0, 1.0).unwrap(),
            Likelihood::Poisson,
        ];
        let mut d = Array3::from_elem((2, 1, 3), -0.5);
        latent_draws_to_natural(&mut d, &fams);
        for s in 0..2 {
            assert_eq!(d[[s, 0, 0]], -0.5);
            assert_eq!(d[[s, 0, 1]], 0.0);
            assert!((d[[s, 0, 2]] - (-0.5f64).exp()).abs() < 1e-15);
        }
    }
}
