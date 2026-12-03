mod bounds;
mod normal;
mod sample;

use ndarray::{Array2, ArrayD, Axis};

use crate::draw::DrawInternals;
use crate::error::ENNError;
use crate::likelihood::{Likelihood, Uncertainty};

pub use bounds::z_crit;
pub use normal::ENNNormal;

#[derive(Debug, Clone, PartialEq)]
pub struct ENNDistribution {
    families: Vec<Likelihood>,
    f: ArrayD<f64>,
    s_epi: ArrayD<f64>,
    s_ale: ArrayD<f64>,
    idx: Option<Array2<i64>>,
}

pub fn as_matrix(a: ArrayD<f64>) -> Result<Array2<f64>, ENNError> {
    a.into_dimensionality()
        .map_err(|e| ENNError::InvalidParameter(format!("expected an [n, m] array: {e}")))
}

fn standard(a: ArrayD<f64>) -> ArrayD<f64> {
    if a.is_standard_layout() {
        a
    } else {
        a.as_standard_layout().into_owned()
    }
}

impl ENNDistribution {
    pub fn new(
        families: Vec<Likelihood>,
        f: ArrayD<f64>,
        s_epi: ArrayD<f64>,
        s_ale: ArrayD<f64>,
        idx: Option<Array2<i64>>,
    ) -> Result<Self, ENNError> {
        let metrics = f.shape().last().copied().unwrap_or(0);
        if families.len() != metrics || f.shape() != s_epi.shape() || f.shape() != s_ale.shape() {
            return Err(ENNError::InvalidShape {
                expected: f.shape().to_vec(),
                got: vec![families.len(), s_epi.len(), s_ale.len()],
            });
        }
        families.iter().try_for_each(Likelihood::validate)?;
        Ok(Self {
            families,
            f: standard(f),
            s_epi: standard(s_epi),
            s_ale: standard(s_ale),
            idx,
        })
    }

    pub(crate) fn from_internals(
        families: &[Likelihood],
        internals: DrawInternals,
        idx: Option<Array2<i64>>,
    ) -> Result<Self, ENNError> {
        Self::new(
            families.to_vec(),
            internals.mu.into_dyn(),
            internals.se_epi.into_dyn(),
            internals.se_ale.into_dyn(),
            idx,
        )
    }

    pub fn families(&self) -> &[Likelihood] {
        &self.families
    }

    pub fn latent_mean(&self) -> &ArrayD<f64> {
        &self.f
    }

    pub fn latent_se(&self, kind: Uncertainty) -> ArrayD<f64> {
        match kind {
            Uncertainty::Epistemic => self.s_epi.clone(),
            Uncertainty::Aleatoric => self.s_ale.clone(),
            Uncertainty::Total => {
                let mut out = self.s_epi.clone();
                out.zip_mut_with(&self.s_ale, |e, &a| *e = kind.combine(*e, a));
                out
            }
        }
    }

    pub fn idx(&self) -> Option<&Array2<i64>> {
        self.idx.as_ref()
    }

    pub fn shape(&self) -> &[usize] {
        self.f.shape()
    }

    pub fn len(&self) -> usize {
        self.f.len()
    }

    pub fn is_empty(&self) -> bool {
        self.f.is_empty()
    }

    pub fn is_closed_form(&self) -> bool {
        self.families.iter().all(Likelihood::is_closed_form)
    }

    #[inline]
    pub(crate) fn family_of(&self, flat: usize) -> &Likelihood {
        &self.families[flat % self.families.len()]
    }

    pub(crate) fn latent_parts_mut(
        &mut self,
    ) -> (&mut ArrayD<f64>, &mut ArrayD<f64>, &mut ArrayD<f64>) {
        (&mut self.f, &mut self.s_epi, &mut self.s_ale)
    }

    pub(crate) fn batch_entry(&self, entry: usize) -> Self {
        let pick = |a: &ArrayD<f64>| a.index_axis(Axis(0), entry).to_owned();
        Self {
            families: self.families.clone(),
            f: pick(&self.f),
            s_epi: pick(&self.s_epi),
            s_ale: pick(&self.s_ale),
            idx: None,
        }
    }

    pub(crate) fn assign_batch_entry(&mut self, entry: usize, value: &Self) {
        self.f.index_axis_mut(Axis(0), entry).assign(&value.f);
        self.s_epi.index_axis_mut(Axis(0), entry).assign(&value.s_epi);
        self.s_ale.index_axis_mut(Axis(0), entry).assign(&value.s_ale);
    }

    pub(crate) fn rescaled_closed_form(&self, scale: &[f64]) -> Self {
        let m = self.families.len();
        let families = self
            .families
            .iter()
            .zip(scale)
            .map(|(fam, &s)| match *fam {
                Likelihood::Censored { lo, hi } => Likelihood::Censored { lo: lo / s, hi: hi / s },
                other => other,
            })
            .collect();
        let div = |a: &ArrayD<f64>| {
            let mut out = a.clone();
            for (i, v) in out.iter_mut().enumerate() {
                if self.families[i % m].standardizes_y() {
                    *v /= scale[i % m];
                }
            }
            out
        };
        Self {
            families,
            f: div(&self.f),
            s_epi: div(&self.s_epi),
            s_ale: div(&self.s_ale),
            idx: self.idx.clone(),
        }
    }
}

#[cfg(test)]
#[path = "distribution/tests_bounds.rs"]
mod tests_bounds;

#[cfg(test)]
#[path = "distribution/tests_sample.rs"]
mod tests_sample;
