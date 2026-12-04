use std::sync::OnceLock;

use super::boundary::boundary_log_integral;
use super::family::Likelihood;
use super::latent::{MAX_NEWTON_ITERS, MAX_NEWTON_STEP, NEWTON_TOL};

pub const NUM_GAUSS_HERMITE: usize = 15;
const NUM_WIDE: usize = 21;
const FAST_SPAN: f64 = 3.0;
const FAST_CURVATURE: f64 = 0.3;
const FAST_SHIFT: f64 = 1.0;
const CHECKED_CURVATURE: f64 = 3.0;
const CHECKED_SHIFT: f64 = 3.0;
const TOP_COEFF_TOL: f64 = 1e-4;
const MAP_SCALE_CAP: f64 = 3.0;
const TAIL_LOG: f64 = 30.0;
const MAX_T: f64 = 30.0;
const MAX_HALVINGS: usize = 10;
const STEP_TOL: f64 = 1e-5;

pub struct GaussHermite {
    pub z: Vec<f64>,
    pub log_w: Vec<f64>,
    top: Vec<[f64; 2]>,
}

fn top_hermite(n: usize, z: f64) -> [f64; 2] {
    let (mut prev, mut cur) = (0.0, 1.0);
    let mut out = [0.0; 2];
    for k in 0..n - 1 {
        if k + 2 >= n {
            out[k + 2 - n] = cur;
        }
        let next = (z * cur - (k as f64).sqrt() * prev) / ((k + 1) as f64).sqrt();
        (prev, cur) = (cur, next);
    }
    out[1] = cur;
    out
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
        let z: Vec<f64> = rule
            .iter()
            .map(|(x, _)| std::f64::consts::SQRT_2 * x)
            .collect();
        Self {
            top: z.iter().map(|&zi| top_hermite(n, zi)).collect(),
            log_w: rule.iter().map(|(_, w)| w.ln() - ln_sqrt_pi).collect(),
            z,
        }
    }

    pub fn shared() -> &'static Self {
        static RULE: OnceLock<GaussHermite> = OnceLock::new();
        RULE.get_or_init(|| Self::new(NUM_GAUSS_HERMITE))
    }

    fn wide() -> &'static Self {
        static RULE: OnceLock<GaussHermite> = OnceLock::new();
        RULE.get_or_init(|| Self::new(NUM_WIDE))
    }
}

pub trait NodeSum {
    fn add(&mut self, g: f64, w: f64);
    fn total(&self) -> f64;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WeightSum(pub f64);

impl NodeSum for WeightSum {
    fn add(&mut self, _g: f64, w: f64) {
        self.0 += w;
    }

    fn total(&self) -> f64 {
        self.0
    }
}

fn curvature_drift(family: &Likelihood, centre: f64, scale: f64, base: f64) -> f64 {
    let (lo, hi) = (centre - FAST_SPAN * scale, centre + FAST_SPAN * scale);
    let drift = [lo, hi, 0.0f64.clamp(lo, hi)]
        .iter()
        .fold(0.0, |m: f64, &g| m.max((family.variance(g) - base).abs()));
    scale * scale * drift
}

pub fn integrand_mode(family: &Likelihood, y: f64, f: f64, s: f64) -> f64 {
    let prec = 1.0 / (s * s);
    let grad = |g: f64| -(g - f) * prec + y - family.mean(g);
    let g0 = grad(f);
    let (mut lo, mut hi) = if g0 >= 0.0 { (f, f + g0 / prec) } else { (f + g0 / prec, f) };
    let mut g = f;
    for _ in 0..MAX_NEWTON_ITERS {
        let d = grad(g);
        if d >= 0.0 {
            lo = g;
        } else {
            hi = g;
        }
        let step = (d / (prec + family.variance(g))).clamp(-MAX_NEWTON_STEP, MAX_NEWTON_STEP);
        let mut next = g + step;
        if !(next > lo && next < hi) {
            next = 0.5 * (lo + hi);
        }
        let done = (next - g).abs() < NEWTON_TOL;
        g = next;
        if done {
            break;
        }
    }
    g
}

struct MappedRule<'a> {
    family: &'a Likelihood,
    y: f64,
    f: f64,
    prec: f64,
    mode: f64,
    scale: f64,
    peak: f64,
}

impl MappedRule<'_> {
    fn log_integrand(&self, g: f64) -> f64 {
        let d = g - self.f;
        -0.5 * d * d * self.prec + self.family.log_kernel(self.y, g)
    }

    fn add_sides<A: NodeSum>(&self, acc: &mut A, h: f64, first: usize, stride: usize) {
        let (e_first, e_stride) = ((first as f64 * h).exp(), (stride as f64 * h).exp());
        let mut e = e_first;
        let mut t = first as f64 * h;
        while t <= MAX_T {
            let (sinh, cosh) = (0.5 * (e - 1.0 / e), 0.5 * (e + 1.0 / e));
            let mut tail = true;
            for g in [self.mode + self.scale * sinh, self.mode - self.scale * sinh] {
                let rel = self.log_integrand(g) - self.peak;
                acc.add(g, rel.exp() * self.scale * cosh);
                tail &= rel.is_nan() || rel < -TAIL_LOG;
            }
            if tail {
                break;
            }
            e *= e_stride;
            t += stride as f64 * h;
        }
    }
}

fn mapped_trapezoid<A: NodeSum>(rule: &mut MappedRule, s: f64, acc: &mut A) -> f64 {
    rule.peak = rule.log_integrand(rule.mode);
    acc.add(rule.mode, rule.scale);
    let mut h = 1.0;
    rule.add_sides(acc, h, 1, 1);
    let mut est = (acc.total() * h).ln();
    for _ in 0..MAX_HALVINGS {
        h *= 0.5;
        rule.add_sides(acc, h, 1, 2);
        let next = (acc.total() * h).ln();
        let settled = (next - est).abs() < STEP_TOL;
        est = next;
        if settled {
            break;
        }
    }
    rule.peak + est - s.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
}

struct Terms<const N: usize> {
    rule: &'static GaussHermite,
    centre: f64,
    scale: f64,
    weight: [f64; N],
    peak: f64,
}

impl<const N: usize> Terms<N> {
    fn new(family: &Likelihood, y: f64, f: f64, s: f64, centre: f64, scale: f64) -> Self {
        let rule = if N == NUM_WIDE { GaussHermite::wide() } else { GaussHermite::shared() };
        debug_assert_eq!(rule.z.len(), N);
        let (shift, ratio) = ((centre - f) / s, scale / s);
        let log_ratio = ratio.ln();
        let mut log_t = [0.0; N];
        for (i, (z, lw)) in rule.z.iter().zip(&rule.log_w).enumerate() {
            let u = shift + ratio * z;
            log_t[i] = family.log_kernel(y, centre + scale * z) + lw + 0.5 * (z * z - u * u) + log_ratio;
        }
        let peak = log_t.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        let weight = log_t.map(|lt| (lt - peak).exp());
        Self { rule, centre, scale, weight, peak }
    }

    fn top_coeff(&self) -> f64 {
        let (mut total, mut top) = (0.0, [0.0; 2]);
        for (&w, h) in self.weight.iter().zip(&self.rule.top) {
            total += w;
            top[0] += w * h[0];
            top[1] += w * h[1];
        }
        top[0].abs().max(top[1].abs()) / total
    }

    fn is_accurate(&self) -> bool {
        self.peak.is_finite() && self.top_coeff() <= TOP_COEFF_TOL
    }

    fn integrate<A: NodeSum>(&self, acc: &mut A) -> f64 {
        if !self.peak.is_finite() {
            return self.peak;
        }
        for (z, &w) in self.rule.z.iter().zip(&self.weight) {
            acc.add(self.centre + self.scale * z, w);
        }
        self.peak + acc.total().ln()
    }
}

pub fn integrate_latent<A: NodeSum>(family: &Likelihood, y: f64, f: f64, s: f64, acc: &mut A) -> f64 {
    tiered(family, y, f, s, acc, false)
}

fn tiered<A: NodeSum>(family: &Likelihood, y: f64, f: f64, s: f64, acc: &mut A, value_only: bool) -> f64 {
    let curvature = curvature_drift(family, f, s, 0.0);
    let shift = s * (y - family.mean(f)).abs();
    if curvature <= FAST_CURVATURE && shift <= FAST_SHIFT {
        return Terms::<NUM_GAUSS_HERMITE>::new(family, y, f, s, f, s).integrate(acc);
    }
    if let Some(value) = value_only.then(|| boundary_log_integral(family, y, f, s)).flatten() {
        return value;
    }
    if curvature <= CHECKED_CURVATURE && shift <= CHECKED_SHIFT {
        let prior = Terms::<NUM_GAUSS_HERMITE>::new(family, y, f, s, f, s);
        if prior.is_accurate() {
            return prior.integrate(acc);
        }
    }
    let prec = 1.0 / (s * s);
    let mode = integrand_mode(family, y, f, s);
    let laplace = 1.0 / (prec + family.variance(mode)).sqrt();
    let drift = curvature_drift(family, mode, laplace, family.variance(mode));
    if drift <= CHECKED_CURVATURE {
        let at_mode = Terms::<NUM_GAUSS_HERMITE>::new(family, y, f, s, mode, laplace);
        if drift <= FAST_CURVATURE || at_mode.is_accurate() {
            return at_mode.integrate(acc);
        }
    }
    let wide = Terms::<NUM_WIDE>::new(family, y, f, s, mode, laplace);
    if wide.is_accurate() {
        return wide.integrate(acc);
    }
    let scale = laplace.min(MAP_SCALE_CAP);
    let mut rule = MappedRule { family, y, f, prec, mode, scale, peak: 0.0 };
    mapped_trapezoid(&mut rule, s, acc)
}

pub fn predictive_log_pmf(family: &Likelihood, y: f64, f: f64, s: f64) -> f64 {
    let log_int = tiered(family, y, f, s, &mut WeightSum::default(), true);
    if !log_int.is_finite() {
        return log_int;
    }
    family.log_base(y) + log_int
}

#[cfg(test)]
#[path = "tests_quadrature.rs"]
mod tests;
