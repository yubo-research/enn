use std::cell::RefCell;
use std::sync::OnceLock;

use super::family::Likelihood;
use crate::normal_cdf::ndtr;

const MIN_SCALE: f64 = 1.0;
const MIN_OFFSET: f64 = -1.0;
const NUM_NODES: usize = 21;
const GUMBEL_RULE: [(f64, f64); NUM_NODES] = [
    (-23.115620004214207, 2.3177955973559575e-10),
    (-20.650960728293224, 2.5738439609741616e-09),
    (-18.326061579515134, 2.479824733376781e-08),
    (-16.13818435092428, 2.078071429745049e-07),
    (-14.08475420315499, 1.5179958866979325e-06),
    (-12.163386240034724, 9.685067483417796e-06),
    (-10.37191404636684, 5.405801141591538e-05),
    (-8.708430553644503, 0.00026426396699718777),
    (-7.17135238027732, 0.0011318138172820907),
    (-5.7595045982908415, 0.004241166987968941),
    (-4.472164468145843, 0.01383638694183421),
    (-3.3088778024136665, 0.038820923662468886),
    (-2.26874530351886, 0.09133904653168569),
    (-1.3490262690236006, 0.17240386547012423),
    (-0.543515028678753, 0.24418513244601697),
    (0.15828210642154494, 0.2375904384689428),
    (0.7705371275860052, 0.14262230263913783),
    (1.3096242898826438, 0.04633229307698557),
    (1.793124481251083, 0.006823873053991553),
    (2.2410338268506536, 0.00034007714909923805),
    (2.685215027929798, 2.9193016650378934e-06),
];

const LOGISTIC_STEP: f64 = 0.8;
const LOGISTIC_HALF_NODES: usize = 30;
const SATURATED_Z: f64 = 8.5;

struct Rule {
    g: Vec<f64>,
    w: Vec<f64>,
}

impl Rule {
    fn log_mass(&self, anchor: f64, centre: f64, s: f64) -> Option<f64> {
        if (anchor - centre) / s < MIN_OFFSET {
            return None;
        }
        let mut total = 0.0;
        for (g, w) in self.g.iter().zip(&self.w) {
            let z = (g - centre) / s;
            if z > SATURATED_Z {
                total += w;
            } else if z > -SATURATED_Z {
                total += w * ndtr(z);
            }
        }
        let value = total.ln();
        value.is_finite().then_some(value)
    }
}

fn gumbel_rule(map: impl Fn(f64) -> f64) -> Rule {
    Rule {
        g: GUMBEL_RULE.iter().map(|&(v, _)| map(v)).collect(),
        w: GUMBEL_RULE.iter().map(|&(_, w)| w).collect(),
    }
}

fn logistic_rule() -> Rule {
    let g: Vec<f64> = (0..=2 * LOGISTIC_HALF_NODES)
        .map(|i| (i as f64 - LOGISTIC_HALF_NODES as f64) * LOGISTIC_STEP)
        .collect();
    let density: Vec<f64> = g.iter().map(|&l| 0.25 / (0.5 * l).cosh().powi(2)).collect();
    let total: f64 = density.iter().sum();
    Rule { g, w: density.iter().map(|d| d / total).collect() }
}

fn binomial_node(v: f64, n: f64) -> f64 {
    (v.exp() / n).exp_m1().ln()
}

thread_local! {
    static BINOMIAL_RULE: RefCell<(u32, f64, Rule)> = const {
        RefCell::new((0, 0.0, Rule { g: Vec::new(), w: Vec::new() }))
    };
}

fn rule_for(family: &Likelihood, y: f64) -> Option<(f64, f64)> {
    match *family {
        Likelihood::Poisson if y == 0.0 => Some((1.0, 0.0)),
        Likelihood::Binomial { num_trials } if y == 0.0 => Some((1.0, f64::from(num_trials))),
        Likelihood::Binomial { num_trials } if y == f64::from(num_trials) => Some((-1.0, f64::from(num_trials))),
        _ => None,
    }
}

pub fn boundary_log_integral(family: &Likelihood, y: f64, f: f64, s: f64) -> Option<f64> {
    if s < MIN_SCALE {
        return None;
    }
    let (sign, n) = rule_for(family, y)?;
    let centre = sign * f;
    if matches!(family, Likelihood::Poisson) {
        static RULE: OnceLock<Rule> = OnceLock::new();
        return RULE.get_or_init(|| gumbel_rule(|v| v)).log_mass(0.0, centre, s);
    }
    if n == 1.0 {
        static RULE: OnceLock<Rule> = OnceLock::new();
        return RULE.get_or_init(logistic_rule).log_mass(0.0, centre, s);
    }
    BINOMIAL_RULE.with(|cell| {
        let mut cached = cell.borrow_mut();
        if cached.0 as f64 != n {
            *cached = (n as u32, binomial_node(0.0, n), gumbel_rule(|v| binomial_node(v, n)));
        }
        cached.2.log_mass(cached.1, centre, s)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

    fn moment(rule: &Rule, p: i32) -> f64 {
        rule.g.iter().zip(&rule.w).map(|(g, w)| w * g.powi(p)).sum()
    }

    #[test]
    fn gumbel_rule_reproduces_the_log_exponential_moments() {
        let rule = gumbel_rule(|v| v);
        let pi2 = std::f64::consts::PI.powi(2);
        assert!((moment(&rule, 0) - 1.0).abs() < 1e-14);
        assert!((moment(&rule, 1) + EULER_GAMMA).abs() < 1e-8);
        assert!((moment(&rule, 2) - EULER_GAMMA.powi(2) - pi2 / 6.0).abs() < 1e-7);
    }

    #[test]
    fn logistic_rule_reproduces_the_logistic_moments() {
        let rule = logistic_rule();
        assert!((moment(&rule, 0) - 1.0).abs() < 1e-14);
        assert!(moment(&rule, 1).abs() < 1e-12);
        assert!((moment(&rule, 2) - std::f64::consts::PI.powi(2) / 3.0).abs() < 1e-7);
    }

    #[test]
    fn only_boundary_values_with_a_wide_latent_use_the_rule() {
        let pois = Likelihood::Poisson;
        let bin = Likelihood::Binomial { num_trials: 10 };
        assert!(boundary_log_integral(&pois, 0.0, -2.0, 3.0).is_some());
        assert!(boundary_log_integral(&bin, 10.0, 2.0, 3.0).is_some());
        assert!(boundary_log_integral(&pois, 1.0, -2.0, 3.0).is_none());
        assert!(boundary_log_integral(&bin, 5.0, 0.0, 3.0).is_none());
        assert!(boundary_log_integral(&pois, 0.0, -2.0, 0.5).is_none());
        assert!(boundary_log_integral(&pois, 0.0, 20.0, 3.0).is_none());
    }
}
