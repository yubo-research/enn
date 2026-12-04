use crate::likelihood::{censored_normal_logpdf, censored_term, GaussHermite, Likelihood};

pub const COUNT_C_GRID: [f64; 5] = [0.1, 0.3, 1.0, 3.0, 10.0];
const MAX_ITERS: usize = 30;
const MAX_HALVINGS: usize = 20;
const STEP_TOL: f64 = 1e-8;

fn predictive_derivs(fam: &Likelihood, y: f64, g: f64, s: f64) -> (f64, f64, f64) {
    if let Likelihood::Censored { lo, hi } = *fam {
        let t = censored_term(y, 1.0 / (s * s), g, lo, hi);
        return (censored_normal_logpdf(y, g, s, lo, hi), t.grad, -t.curvature);
    }
    let gh = GaussHermite::shared();
    let terms: Vec<(f64, f64, f64)> = gh
        .z
        .iter()
        .zip(&gh.log_w)
        .map(|(z, lw)| {
            let node = g + s * z;
            (fam.log_kernel(y, node) + lw, y - fam.mean(node), fam.variance(node))
        })
        .collect();
    let max = terms.iter().map(|t| t.0).fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return (max, 0.0, 0.0);
    }
    let weights: Vec<f64> = terms.iter().map(|t| (t.0 - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    let (mut d1, mut d1sq, mut var) = (0.0, 0.0, 0.0);
    for (w, t) in weights.iter().zip(&terms) {
        let r = w / total;
        d1 += r * t.1;
        d1sq += r * t.1 * t.1;
        var += r * t.2;
    }
    (fam.log_base(y) + max + total.ln(), d1, d1sq - d1 * d1 - var)
}

struct Column<'a> {
    fam: &'a Likelihood,
    f: &'a [f64],
    s: &'a [f64],
    y: &'a [f64],
}

impl Column<'_> {
    fn objective(&self, a: f64, b: f64, c: f64) -> (f64, [f64; 2], [[f64; 2]; 2]) {
        let (mut l, mut g, mut h) = (0.0, [0.0; 2], [[0.0; 2]; 2]);
        for i in 0..self.f.len() {
            let fi = self.f[i];
            let (lp, d1, d2) = predictive_derivs(self.fam, self.y[i], a + b * fi, c * self.s[i]);
            l += lp;
            g[0] += d1;
            g[1] += d1 * fi;
            h[0][0] += d2;
            h[0][1] += d2 * fi;
            h[1][1] += d2 * fi * fi;
        }
        h[1][0] = h[0][1];
        (l, g, h)
    }

    fn best_ab(&self, c: f64) -> (f64, f64, f64) {
        let (mut a, mut b) = (0.0, 1.0);
        let (mut l, mut g, mut h) = self.objective(a, b, c);
        for _ in 0..MAX_ITERS {
            let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
            if !det.is_finite() || det.abs() <= 1e-300 || !l.is_finite() {
                break;
            }
            let da = -(h[1][1] * g[0] - h[0][1] * g[1]) / det;
            let db = -(h[0][0] * g[1] - h[1][0] * g[0]) / det;
            let mut t = 1.0;
            let mut moved = false;
            for _ in 0..MAX_HALVINGS {
                let next = self.objective(a + t * da, b + t * db, c);
                if next.0 > l {
                    (a, b) = (a + t * da, b + t * db);
                    (l, g, h) = next;
                    moved = true;
                    break;
                }
                t *= 0.5;
            }
            if !moved || (t * da).abs().max((t * db).abs()) < STEP_TOL {
                break;
            }
        }
        (a, b, l)
    }
}

pub fn fit_likelihood_column(fam: &Likelihood, f: &[f64], s: &[f64], y: &[f64]) -> (f64, f64, f64) {
    if f.len() < 2 {
        return (0.0, 1.0, 1.0);
    }
    let col = Column { fam, f, s, y };
    let mut best = (0.0, 1.0, 1.0);
    let mut best_l = col.objective(0.0, 1.0, 1.0).0;
    for c in COUNT_C_GRID {
        let (a, b, l) = col.best_ab(c);
        if l > best_l {
            best = (a, b, c);
            best_l = l;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivatives_match_finite_differences() {
        for fam in [Likelihood::Poisson, Likelihood::Binomial { num_trials: 6 }] {
            let (y, g, s) = (2.0, 0.3, 0.7);
            let h = 1e-5;
            let (l0, d1, d2) = predictive_derivs(&fam, y, g, s);
            let (lp, d1p, _) = predictive_derivs(&fam, y, g + h, s);
            let (lm, d1m, _) = predictive_derivs(&fam, y, g - h, s);
            assert!(((lp - lm) / (2.0 * h) - d1).abs() < 1e-6, "{fam:?} d1");
            assert!(((d1p - d1m) / (2.0 * h) - d2).abs() < 1e-5, "{fam:?} d2");
            let direct = crate::likelihood::predictive_log_pmf(&fam, y, g, s);
            assert!((l0 - direct).abs() < 1e-12);
        }
    }

    #[test]
    fn recovers_a_shift_and_never_does_worse_than_identity() {
        let fam = Likelihood::Poisson;
        let f: Vec<f64> = (0..200).map(|i| -1.0 + 3.0 * i as f64 / 200.0).collect();
        let s = vec![0.05; f.len()];
        let y: Vec<f64> = f.iter().map(|&fi| (fi + 0.7f64).exp().round()).collect();
        let (a, b, c) = fit_likelihood_column(&fam, &f, &s, &y);
        assert!((a - 0.7).abs() < 0.15 && (b - 1.0).abs() < 0.15, "a={a} b={b}");
        assert!(COUNT_C_GRID.contains(&c));
        let col = Column { fam: &fam, f: &f, s: &s, y: &y };
        assert!(col.objective(a, b, c).0 >= col.objective(0.0, 1.0, 1.0).0);
        assert_eq!(fit_likelihood_column(&fam, &f[..1], &s[..1], &y[..1]), (0.0, 1.0, 1.0));
    }

    #[test]
    fn censored_calibration_recovers_a_shift_and_keeps_saturated_mass() {
        let fam = Likelihood::censored(0.0, 1.0).unwrap();
        let (l0, d1, d2) = predictive_derivs(&fam, 1.0, 0.8, 0.3);
        let (lp, d1p, _) = predictive_derivs(&fam, 1.0, 0.8 + 1e-5, 0.3);
        assert!((l0 - censored_normal_logpdf(1.0, 0.8, 0.3, 0.0, 1.0)).abs() < 1e-15);
        assert!(((lp - l0) / 1e-5 - d1).abs() < 1e-4 && ((d1p - d1) / 1e-5 - d2).abs() < 1e-4);
        let f: Vec<f64> = (0..200).map(|i| -0.5 + 2.0 * i as f64 / 200.0).collect();
        let s = vec![0.1; f.len()];
        let y: Vec<f64> = f.iter().map(|&fi| (fi + 0.3).clamp(0.0, 1.0)).collect();
        let (a, b, c) = fit_likelihood_column(&fam, &f, &s, &y);
        assert!((a - 0.3).abs() < 0.05 && (b - 1.0).abs() < 0.05, "a={a} b={b} c={c}");
        let sat = vec![1.0; 20];
        let (a, b, c) = fit_likelihood_column(&fam, &[2.0; 20], &[0.5; 20], &sat);
        assert!(c > 0.0, "a saturated column must keep a positive scale: c={c}");
        assert!(censored_normal_logpdf(1.0, a + b * 2.0, c * 0.5, 0.0, 1.0) >= (0.97f64).ln());
    }
}
