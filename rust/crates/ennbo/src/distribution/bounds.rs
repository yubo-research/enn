use ndarray::ArrayD;

use super::ENNDistribution;
use crate::error::ENNError;
use crate::likelihood::{CountPmf, Likelihood, Uncertainty};
use crate::normal_cdf::ndtr;

pub fn z_crit(level: f64) -> Result<f64, ENNError> {
    if !(0.0 < level && level < 1.0) {
        return Err(ENNError::InvalidParameter(format!(
            "level must be in (0, 1), got {level}"
        )));
    }
    Ok(crate::ndtri::ndtri(0.5 * (1.0 + level)))
}

type Bounds = (ArrayD<f64>, ArrayD<f64>);

fn count_quantiles(pmf: &CountPmf, level: f64) -> (f64, f64) {
    (pmf.quantile(0.5 * (1.0 - level)), pmf.quantile(0.5 * (1.0 + level)))
}

impl ENNDistribution {
    pub fn mean(&self) -> ArrayD<f64> {
        let mut out = self.f.clone();
        for (i, v) in out.iter_mut().enumerate() {
            *v = self.family_of(i).mean(*v);
        }
        out
    }

    pub fn latent_confidence_bounds(&self, level: f64, kind: Uncertainty) -> Result<Bounds, ENNError> {
        Ok(self.latent_bounds_at_z(z_crit(level)?, kind))
    }

    pub(crate) fn latent_bounds_at_z(&self, z: f64, kind: Uncertainty) -> Bounds {
        let s = self.latent_se(kind);
        let mut lo = self.f.clone();
        let mut hi = self.f.clone();
        lo.zip_mut_with(&s, |f, &s| *f -= z * s);
        hi.zip_mut_with(&s, |f, &s| *f += z * s);
        (lo, hi)
    }

    pub fn confidence_bounds(&self, level: f64, kind: Uncertainty) -> Result<Bounds, ENNError> {
        Ok(self.bounds_at_z(z_crit(level)?, kind))
    }

    pub fn confidence_width(&self, level: f64, kind: Uncertainty) -> Result<ArrayD<f64>, ENNError> {
        let z = z_crit(level)?;
        let (lo, hi) = self.bounds_at_z(z, kind);
        let (llo, lhi) = self.latent_bounds_at_z(z, kind);
        let s = self.latent_se(kind);
        let mut width = hi.clone();
        for (i, w) in width.iter_mut().enumerate() {
            let flat = |a: &ArrayD<f64>| a.as_slice().expect("standard layout")[i];
            let unclipped = self.family_of(i).is_closed_form()
                && flat(&lo) == flat(&llo)
                && flat(&hi) == flat(&lhi);
            *w = if unclipped { 2.0 * z * flat(&s) } else { flat(&hi) - flat(&lo) };
        }
        Ok(width)
    }

    pub(crate) fn bounds_at_z(&self, z: f64, kind: Uncertainty) -> Bounds {
        let level = 2.0 * ndtr(z) - 1.0;
        let (mut lo, mut hi) = self.latent_bounds_at_z(z, kind);
        let s_epi = self.s_epi.as_slice().expect("standard layout");
        for (i, (l, h)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
            let fam = self.family_of(i);
            let f = self.f.as_slice().expect("standard layout")[i];
            (*l, *h) = element_bounds(fam, f, s_epi[i], z, level, kind, (*l, *h));
        }
        (lo, hi)
    }
}

fn element_bounds(
    fam: &Likelihood,
    f: f64,
    s_epi: f64,
    z: f64,
    level: f64,
    kind: Uncertainty,
    latent: (f64, f64),
) -> (f64, f64) {
    if fam.is_closed_form() {
        return (fam.clip(latent.0), fam.clip(latent.1));
    }
    let epi = (fam.mean(f - z * s_epi), fam.mean(f + z * s_epi));
    match kind {
        Uncertainty::Epistemic => epi,
        Uncertainty::Aleatoric => count_quantiles(&CountPmf::at(fam, f), level),
        Uncertainty::Total => {
            let ale = count_quantiles(&CountPmf::at(fam, f), level);
            let mix = count_quantiles(&CountPmf::mixture(fam, f, s_epi, 0.5 * (1.0 + level)), level);
            (
                mix.0.min(ale.0).min(epi.0.floor()),
                mix.1.max(ale.1).max(epi.1.ceil()),
            )
        }
    }
}
