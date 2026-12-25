use serde::{Deserialize, Serialize};

use crate::error::ENNError;

pub const F_LIMIT: f64 = 30.0;
const MEAN_FLOOR: f64 = 1e-6;

const LANCZOS_G: f64 = 7.0;
const LANCZOS_COEF: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

pub fn ln_gamma(x: f64) -> f64 {
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = LANCZOS_COEF[0];
    let t = x + LANCZOS_G + 0.5;
    for (i, c) in LANCZOS_COEF.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn sigmoid(f: f64) -> f64 {
    if f >= 0.0 {
        1.0 / (1.0 + (-f).exp())
    } else {
        let e = f.exp();
        e / (1.0 + e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(into = "FamilyRecord", try_from = "FamilyRecord")]
pub enum Likelihood {
    Gaussian,
    Censored { lo: f64, hi: f64 },
    Binomial { num_trials: u32 },
    Poisson,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "lowercase")]
pub enum FamilyRecord {
    Gaussian,
    Censored { lo: Option<f64>, hi: Option<f64> },
    Binomial { num_trials: u32 },
    Poisson,
}

impl From<Likelihood> for FamilyRecord {
    fn from(f: Likelihood) -> Self {
        let finite = |v: f64| v.is_finite().then_some(v);
        match f {
            Likelihood::Gaussian => Self::Gaussian,
            Likelihood::Censored { lo, hi } => Self::Censored {
                lo: finite(lo),
                hi: finite(hi),
            },
            Likelihood::Binomial { num_trials } => Self::Binomial { num_trials },
            Likelihood::Poisson => Self::Poisson,
        }
    }
}

impl TryFrom<FamilyRecord> for Likelihood {
    type Error = ENNError;
    fn try_from(r: FamilyRecord) -> Result<Self, ENNError> {
        match r {
            FamilyRecord::Gaussian => Ok(Self::Gaussian),
            FamilyRecord::Censored { lo, hi } => {
                Self::censored(lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY))
            }
            FamilyRecord::Binomial { num_trials } => Self::binomial(num_trials),
            FamilyRecord::Poisson => Ok(Self::Poisson),
        }
    }
}

impl Likelihood {
    pub fn censored(lo: f64, hi: f64) -> Result<Self, ENNError> {
        let out = Self::Censored { lo, hi };
        out.validate()?;
        Ok(out)
    }

    pub fn binomial(num_trials: u32) -> Result<Self, ENNError> {
        let out = Self::Binomial { num_trials };
        out.validate()?;
        Ok(out)
    }

    pub fn bernoulli() -> Self {
        Self::Binomial { num_trials: 1 }
    }

    pub fn from_name(name: &str, num_trials: Option<u32>) -> Result<Self, ENNError> {
        Self::from_parts(name, num_trials, None, None)
    }

    pub fn from_parts(
        name: &str,
        num_trials: Option<u32>,
        lo: Option<f64>,
        hi: Option<f64>,
    ) -> Result<Self, ENNError> {
        let record = match (name.to_ascii_lowercase().as_str(), num_trials, lo, hi) {
            ("gaussian", None, None, None) => FamilyRecord::Gaussian,
            ("censored", None, lo, hi) => FamilyRecord::Censored { lo, hi },
            ("bernoulli", None | Some(1), None, None) => FamilyRecord::Binomial { num_trials: 1 },
            ("binomial", Some(num_trials), None, None) => FamilyRecord::Binomial { num_trials },
            ("poisson", None, None, None) => FamilyRecord::Poisson,
            (other, n, lo, hi) => {
                return Err(ENNError::InvalidParameter(format!(
                    "unsupported likelihood family {other:?} with num_trials={n:?}, lo={lo:?}, \
                     hi={hi:?}; expected 'gaussian', 'censored' (with lo and/or hi), 'bernoulli', \
                     'binomial' (with num_trials) or 'poisson'"
                )))
            }
        };
        Self::try_from(record)
    }

    pub fn parts(&self) -> (&'static str, Option<u32>, Option<f64>, Option<f64>) {
        match *self {
            Self::Gaussian => ("gaussian", None, None, None),
            Self::Censored { lo, hi } => ("censored", None, Some(lo), Some(hi)),
            Self::Binomial { num_trials } => ("binomial", Some(num_trials), None, None),
            Self::Poisson => ("poisson", None, None, None),
        }
    }

    pub fn validate(&self) -> Result<(), ENNError> {
        match *self {
            Self::Censored { lo, hi } => {
                let open = lo == f64::NEG_INFINITY && hi == f64::INFINITY;
                let bad_side =
                    lo.is_nan() || hi.is_nan() || lo == f64::INFINITY || hi == f64::NEG_INFINITY;
                if open || bad_side || lo >= hi {
                    return Err(ENNError::InvalidParameter(format!(
                        "Censored bounds must satisfy lo < hi with at most one infinite side, \
                         got [{lo}, {hi}]"
                    )));
                }
                Ok(())
            }
            Self::Binomial { num_trials: 0 } => Err(ENNError::InvalidParameter(
                "binomial family requires num_trials >= 1".into(),
            )),
            _ => Ok(()),
        }
    }

    pub fn is_closed_form(&self) -> bool {
        matches!(self, Self::Gaussian | Self::Censored { .. })
    }

    pub fn standardizes_y(&self) -> bool {
        self.is_closed_form()
    }

    pub fn rescaled(self, scale: f64) -> Self {
        match self {
            Self::Censored { lo, hi } => Self::Censored {
                lo: lo / scale,
                hi: hi / scale,
            },
            other => other,
        }
    }

    pub fn support(&self) -> (f64, f64) {
        match *self {
            Self::Gaussian => (f64::NEG_INFINITY, f64::INFINITY),
            Self::Censored { lo, hi } => (lo, hi),
            Self::Binomial { num_trials } => (0.0, f64::from(num_trials)),
            Self::Poisson => (0.0, f64::INFINITY),
        }
    }

    pub fn clip(&self, v: f64) -> f64 {
        let (lo, hi) = self.support();
        v.clamp(lo, hi)
    }

    pub fn mean(&self, f: f64) -> f64 {
        match *self {
            Self::Gaussian => f,
            Self::Censored { lo, hi } => f.clamp(lo, hi),
            Self::Binomial { num_trials } => f64::from(num_trials) * sigmoid(f),
            Self::Poisson => f.clamp(-F_LIMIT, F_LIMIT).exp(),
        }
    }

    pub fn variance(&self, f: f64) -> f64 {
        match *self {
            Self::Gaussian | Self::Censored { .. } => 1.0,
            Self::Binomial { num_trials } => {
                let p = sigmoid(f);
                f64::from(num_trials) * p * (1.0 - p)
            }
            Self::Poisson => self.mean(f),
        }
    }

    pub fn link(&self, m: f64) -> f64 {
        match *self {
            Self::Gaussian | Self::Censored { .. } => m,
            Self::Binomial { num_trials } => {
                let n = f64::from(num_trials);
                let p = m.clamp(MEAN_FLOOR, n - MEAN_FLOOR) / n;
                (p / (1.0 - p)).ln()
            }
            Self::Poisson => m.max(MEAN_FLOOR).ln(),
        }
    }

    pub fn log_base(&self, y: f64) -> f64 {
        match *self {
            Self::Gaussian | Self::Censored { .. } => -0.5 * (2.0 * std::f64::consts::PI).ln(),
            Self::Binomial { num_trials } => {
                let n = f64::from(num_trials);
                ln_gamma(n + 1.0) - ln_gamma(y + 1.0) - ln_gamma(n - y + 1.0)
            }
            Self::Poisson => -ln_gamma(y + 1.0),
        }
    }

    pub fn log_kernel(&self, y: f64, f: f64) -> f64 {
        match *self {
            Self::Gaussian | Self::Censored { .. } => -0.5 * (y - f) * (y - f),
            Self::Binomial { num_trials } => y * f - f64::from(num_trials) * softplus(f),
            Self::Poisson => {
                let fc = f.clamp(-F_LIMIT, F_LIMIT);
                y * fc - fc.exp()
            }
        }
    }

    pub fn log_pmf(&self, y: f64, f: f64) -> f64 {
        self.log_base(y) + self.log_kernel(y, f)
    }

    pub fn check_y(&self, y: f64) -> Result<(), ENNError> {
        self.check_pooled_y(y, 1)
    }

    pub fn check_pooled_y(&self, y: f64, num_trials: u64) -> Result<(), ENNError> {
        let (lo, mut hi) = self.support();
        if !self.is_closed_form() {
            hi *= num_trials as f64;
        }
        let integral = self.is_closed_form() || y == y.round();
        if y.is_finite() && y >= lo && y <= hi && integral {
            return Ok(());
        }
        Err(ENNError::InvalidParameter(format!(
            "y = {y} is outside the support of {num_trials} trial(s) of the {self:?} likelihood"
        )))
    }
}

pub fn resolve_families(
    families: Option<Vec<Likelihood>>,
    num_metrics: usize,
) -> Result<Vec<Likelihood>, ENNError> {
    let families = families.unwrap_or_else(|| vec![Likelihood::Gaussian; num_metrics]);
    if families.len() != num_metrics {
        return Err(ENNError::InvalidParameter(format!(
            "got {} likelihood families for {num_metrics} metrics",
            families.len()
        )));
    }
    families.iter().try_for_each(Likelihood::validate)?;
    Ok(families)
}

pub fn check_rows(families: &[Likelihood], y: ndarray::ArrayView2<f64>) -> Result<(), ENNError> {
    check_pooled_rows(families, y, None)
}

pub fn check_count_yvar(
    families: &[Likelihood],
    yvar: Option<&ndarray::ArrayView2<f64>>,
) -> Result<(), ENNError> {
    let Some(yvar) = yvar else {
        return Ok(());
    };
    for (j, fam) in families.iter().enumerate() {
        if !fam.is_closed_form() && yvar.column(j).iter().any(|&v| v != 0.0) {
            return Err(ENNError::InvalidParameter(format!(
                "train_yvar of metric {j} must be 0: a count likelihood fixes the noise"
            )));
        }
    }
    Ok(())
}

pub fn check_pooled_rows(
    families: &[Likelihood],
    y: ndarray::ArrayView2<f64>,
    num_trials: Option<&[u64]>,
) -> Result<(), ENNError> {
    if y.ncols() != families.len() {
        return Err(ENNError::InvalidShape {
            expected: vec![y.nrows(), families.len()],
            got: y.shape().to_vec(),
        });
    }
    for (i, row) in y.rows().into_iter().enumerate() {
        for (j, fam) in families.iter().enumerate() {
            fam.check_pooled_y(row[j], num_trials.map_or(1, |t| t[i]))
                .map_err(|e| ENNError::InvalidParameter(format!("y[{i},{j}]: {e}")))?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "tests_family.rs"]
mod tests;
