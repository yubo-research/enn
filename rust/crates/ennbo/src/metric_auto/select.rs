use serde::{Deserialize, Serialize};

use super::confirm::gain_z;
use crate::error::ENNError;
use crate::metric_candidates::{permutation_weights, ridge_weights, PermutationInput};
use crate::metric_loo::{loo_loglik_many, loo_loglik_many_on, LOO_GATE_QUERIES, LOO_QUERIES};
use crate::metric_probe::MAX_PROBE_ROWS;
use crate::metric_weights::{
    too_few_rows, unweighted, validate_tied_dims, Dependence, DEPENDENCE_FLOOR,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MetricMethod {
    Sobol,
    Ridge,
    Permutation,
}

impl MetricMethod {
    pub fn name(self) -> &'static str {
        match self {
            Self::Sobol => "sobol",
            Self::Ridge => "ridge",
            Self::Permutation => "permutation",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AutoFit {
    pub weights: Vec<f64>,
    pub gain: f64,
    pub se: f64,
    pub method: Option<MetricMethod>,
    pub dependence: Option<Dependence>,
}

pub(super) fn paired_se(a: &[f64], b: &[f64]) -> f64 {
    let q = a.len().min(b.len());
    if q < 2 {
        return 0.0;
    }
    let diff: Vec<f64> = a.iter().zip(b).map(|(u, v)| u - v).collect();
    let mean = diff.iter().sum::<f64>() / q as f64;
    let var = diff.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (q - 1) as f64;
    (var / q as f64).sqrt()
}

fn candidate_rows(x: &[f64], n: usize, d: usize, y: &[f64], m: usize) -> (Vec<f64>, Vec<f64>) {
    let take = n.min(MAX_PROBE_ROWS);
    let mut xs = Vec::with_capacity(take * d);
    let mut ys = Vec::with_capacity(take * m);
    for t in 0..take {
        let i = t * n / take;
        xs.extend_from_slice(&x[i * d..(i + 1) * d]);
        ys.extend_from_slice(&y[i * m..(i + 1) * m]);
    }
    (xs, ys)
}

pub const AUTO_DECISIVE_Z: f64 = 6.0;

pub(super) fn rescore_undecided(
    x: &[f64],
    (n, d): (usize, usize),
    (y, m, k): (&[f64], usize, usize),
    learned: bool,
    fit: &mut AutoFit,
) {
    let z = gain_z(fit.gain, fit.se);
    let toward = if learned { -z } else { z };
    if n <= LOO_QUERIES || is_uniform(&fit.weights) || !(toward > 0.0 && toward <= AUTO_DECISIVE_Z) {
        return;
    }
    let ones = vec![1.0; d];
    let scored = [ones.as_slice(), fit.weights.as_slice()];
    let s = loo_loglik_many_on(x, (n, d, LOO_GATE_QUERIES), y, m, &scored, k);
    fit.gain = s[1].0 - s[0].0;
    fit.se = paired_se(&s[1].1, &s[0].1);
}

fn is_uniform(w: &[f64]) -> bool {
    w.first().is_some_and(|&w0| w.iter().all(|&v| v == w0))
}

pub fn auto_fit(
    x: &[f64],
    n: usize,
    d: usize,
    y: &[f64],
    m: usize,
    k: usize,
    tied: &[Vec<usize>],
) -> Result<AutoFit, ENNError> {
    validate_tied_dims(tied, d)?;
    let ones = vec![1.0; d];
    if too_few_rows(n) {
        return Ok(AutoFit {
            weights: ones,
            gain: f64::NEG_INFINITY,
            se: 0.0,
            method: None,
            dependence: None,
        });
    }
    let dep = Dependence::new(x, n, d, y, m, tied)?;
    let sobol = dep.weights(DEPENDENCE_FLOOR, None);
    let (xs, ys) = candidate_rows(x, n, d, y, m);
    let ns = ys.len() / m;
    let ridge = ridge_weights(&xs, ns, d, &ys, m, tied);
    let uniform = unweighted(&xs, ns, d, tied);
    let permutation = permutation_weights(&PermutationInput {
        x: &xs,
        n: ns,
        d,
        y: &ys,
        m,
        tied,
        base: &uniform,
        k,
    });
    let candidates = [
        (MetricMethod::Sobol, sobol),
        (MetricMethod::Ridge, ridge),
        (MetricMethod::Permutation, permutation),
    ];
    let scored: Vec<&[f64]> = std::iter::once(ones.as_slice())
        .chain(
            candidates
                .iter()
                .filter(|(_, w)| !is_uniform(w))
                .map(|(_, w)| w.as_slice()),
        )
        .collect();
    let mut logliks = if scored.len() > 1 {
        loo_loglik_many(x, (n, d), y, m, &scored, k).into_iter()
    } else {
        Vec::new().into_iter()
    };
    let reference = logliks.next();
    let mut best = AutoFit {
        weights: ones,
        gain: f64::NEG_INFINITY,
        se: 0.0,
        method: None,
        dependence: Some(dep),
    };
    for (method, w) in candidates {
        let (gain, se) = match (is_uniform(&w), &reference) {
            (false, Some((base, base_rows))) => {
                let (score, rows) = logliks.next().expect("one score per non-uniform candidate");
                (score - base, paired_se(&rows, base_rows))
            }
            _ => (0.0, 0.0),
        };
        if best.method.is_none() || gain > best.gain {
            best.weights = w;
            best.gain = gain;
            best.se = se;
            best.method = Some(method);
        }
    }
    Ok(best)
}
