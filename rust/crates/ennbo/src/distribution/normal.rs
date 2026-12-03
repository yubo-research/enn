use std::ops::Deref;

use ndarray::ArrayD;

use super::ENNDistribution;
use crate::error::ENNError;
use crate::likelihood::Uncertainty;

#[derive(Debug, Clone, PartialEq)]
pub struct ENNNormal(ENNDistribution);

impl ENNNormal {
    pub fn mu(&self) -> &ArrayD<f64> {
        self.0.latent_mean()
    }

    pub fn se(&self) -> ArrayD<f64> {
        self.0.latent_se(Uncertainty::Total)
    }

    pub fn se_epi(&self) -> ArrayD<f64> {
        self.0.latent_se(Uncertainty::Epistemic)
    }

    pub fn se_ale(&self) -> ArrayD<f64> {
        self.0.latent_se(Uncertainty::Aleatoric)
    }

    pub fn into_inner(self) -> ENNDistribution {
        self.0
    }
}

impl From<ENNNormal> for ENNDistribution {
    fn from(n: ENNNormal) -> Self {
        n.0
    }
}

impl TryFrom<ENNDistribution> for ENNNormal {
    type Error = ENNError;
    fn try_from(d: ENNDistribution) -> Result<Self, ENNError> {
        if !d.is_closed_form() {
            return Err(ENNError::InvalidParameter(format!(
                "ENNNormal needs every metric to be Gaussian or Censored, got {:?}",
                d.families()
            )));
        }
        Ok(Self(d))
    }
}

impl Deref for ENNNormal {
    type Target = ENNDistribution;
    fn deref(&self) -> &ENNDistribution {
        &self.0
    }
}
