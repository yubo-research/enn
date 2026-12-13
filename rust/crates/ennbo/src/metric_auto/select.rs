use serde::{Deserialize, Serialize};

use crate::error::ENNError;
use crate::metric_candidates::{permutation_weights, ridge_weights, PermutationInput};
use crate::metric_loo::loo_loglik;
use crate::metric_weights::{
    dependence_weights, too_few_rows, unweighted, validate_tied_dims, DEPENDENCE_FLOOR,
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
    pub method: Option<MetricMethod>,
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
            method: None,
        });
    }
    let sobol = dependence_weights(x, n, d, y, m, tied, DEPENDENCE_FLOOR)?;
    let ridge = ridge_weights(x, n, d, y, m, tied);
    let uniform = unweighted(x, n, d, tied);
    let permutation = permutation_weights(&PermutationInput {
        x,
        n,
        d,
        y,
        m,
        tied,
        base: &uniform,
        k,
    });
    let reference = loo_loglik(x, n, d, y, m, &ones, k);
    let mut best = AutoFit {
        weights: ones,
        gain: f64::NEG_INFINITY,
        method: None,
    };
    for (method, w) in [
        (MetricMethod::Sobol, sobol),
        (MetricMethod::Ridge, ridge),
        (MetricMethod::Permutation, permutation),
    ] {
        let gain = loo_loglik(x, n, d, y, m, &w, k) - reference;
        if best.method.is_none() || gain > best.gain {
            best = AutoFit {
                weights: w,
                gain,
                method: Some(method),
            };
        }
    }
    Ok(best)
}
