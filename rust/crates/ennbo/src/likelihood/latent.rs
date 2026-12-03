use std::sync::OnceLock;

use super::family::Likelihood;

pub const NEWTON_TOL: f64 = 1e-6;
pub const MAX_NEWTON_ITERS: usize = 50;
pub const MAX_NEWTON_STEP: f64 = 2.0;
pub const NUM_GAUSS_HERMITE: usize = 15;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentPrior {
    pub precision: f64,
    pub centre: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentMode {
    pub f: f64,
    pub s: f64,
    pub iters: usize,
}

#[inline]
pub fn count_weight(c_epi: f64, c_ale: f64, d2: f64) -> f64 {
    1.0 / (c_ale + c_epi * d2).max(crate::error::EPS_VAR)
}

pub fn solve_latent(family: &Likelihood, w_sum: f64, wy: f64, prior: LatentPrior) -> LatentMode {
    let LatentPrior {
        precision: tau,
        centre: f0,
    } = prior;
    let m0 = family.mean(f0);
    let mut f = family.link((wy + tau * m0) / (w_sum + tau));
    let mut iters = MAX_NEWTON_ITERS;
    for it in 1..=MAX_NEWTON_ITERS {
        let grad = -tau * (f - f0) + wy - w_sum * family.mean(f);
        let hess = tau + w_sum * family.variance(f);
        let step = (grad / hess).clamp(-MAX_NEWTON_STEP, MAX_NEWTON_STEP);
        f += step;
        if step.abs() < NEWTON_TOL {
            iters = it;
            break;
        }
    }
    let s = 1.0 / (tau + w_sum * family.variance(f)).sqrt();
    LatentMode { f, s, iters }
}

pub struct GaussHermite {
    pub z: Vec<f64>,
    pub log_w: Vec<f64>,
}

fn hermite_and_derivative(n: usize, x: f64) -> (f64, f64) {
    let pi_quarter = std::f64::consts::PI.powf(-0.25);
    let (mut p1, mut p2) = (pi_quarter, 0.0);
    for j in 1..=n {
        let p3 = p2;
        p2 = p1;
        p1 = x * (2.0 / j as f64).sqrt() * p2 - ((j as f64 - 1.0) / j as f64).sqrt() * p3;
    }
    (p1, (2.0 * n as f64).sqrt() * p2)
}

fn physicists_rule(n: usize) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(n);
    let nf = n as f64;
    let mut x = 0.0;
    for i in 0..n.div_ceil(2) {
        x = match i {
            0 => (2.0 * nf + 1.0).sqrt() - 1.85575 * (2.0 * nf + 1.0).powf(-1.0 / 6.0),
            1 => x - 1.14 * nf.powf(0.426) / x,
            2 => 1.86 * x - 0.86 * out[0].0,
            3 => 1.91 * x - 0.91 * out[1].0,
            _ => 2.0 * x - out[i - 2].0,
        };
        let mut pp = 1.0;
        for _ in 0..100 {
            let (p, d) = hermite_and_derivative(n, x);
            pp = d;
            let dx = p / d;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        out.push((x, 2.0 / (pp * pp)));
    }
    let mirrored: Vec<(f64, f64)> = out
        .iter()
        .take(n / 2)
        .rev()
        .map(|&(x, w)| (-x, w))
        .collect();
    out.extend(mirrored);
    out
}

impl GaussHermite {
    pub fn new(n: usize) -> Self {
        let rule = physicists_rule(n);
        let ln_sqrt_pi = 0.5 * std::f64::consts::PI.ln();
        Self {
            z: rule
                .iter()
                .map(|(x, _)| std::f64::consts::SQRT_2 * x)
                .collect(),
            log_w: rule.iter().map(|(_, w)| w.ln() - ln_sqrt_pi).collect(),
        }
    }

    pub fn shared() -> &'static Self {
        static RULE: OnceLock<GaussHermite> = OnceLock::new();
        RULE.get_or_init(|| Self::new(NUM_GAUSS_HERMITE))
    }
}

pub fn predictive_log_pmf(family: &Likelihood, y: f64, f: f64, s: f64) -> f64 {
    let gh = GaussHermite::shared();
    let (mut max, mut sum) = (f64::NEG_INFINITY, 0.0);
    for (z, lw) in gh.z.iter().zip(&gh.log_w) {
        let t = family.log_kernel(y, f + s * z) + lw;
        if t > max {
            sum = sum * (max - t).exp() + 1.0;
            max = t;
        } else {
            sum += (t - max).exp();
        }
    }
    if !max.is_finite() {
        return max;
    }
    family.log_base(y) + max + sum.ln()
}

#[cfg(test)]
#[path = "tests_latent.rs"]
mod tests;
