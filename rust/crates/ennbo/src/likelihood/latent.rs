use super::family::Likelihood;

pub const NEWTON_TOL: f64 = 1e-6;
pub const MAX_NEWTON_ITERS: usize = 50;
pub const MAX_NEWTON_STEP: f64 = 2.0;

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

#[cfg(test)]
#[path = "tests_latent.rs"]
mod tests;
