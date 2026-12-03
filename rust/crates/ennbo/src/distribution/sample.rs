use ndarray::{ArrayD, ArrayViewD};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use super::ENNDistribution;
use crate::error::ENNError;
use crate::likelihood::{
    censored_normal_logpdf, predictive_log_pmf, CountPmf, Likelihood, Uncertainty,
};

const COUNT_STREAM: u64 = 0x9E37_79B9_7F4A_7C15;

fn normals(len: usize, seed: u64, clip: Option<f64>) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len)
        .map(|_| {
            let u1 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
            let u2 = rng.random::<f64>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            match clip {
                Some(c) => z.clamp(-c, c),
                None => z,
            }
        })
        .collect()
}

struct Element<'a> {
    fam: &'a Likelihood,
    f: f64,
    s_epi: f64,
    s_ale: f64,
}

impl Element<'_> {
    fn draw(&self, kind: Uncertainty, eps: f64, u: &mut impl FnMut() -> f64, plug_in: Option<&CountPmf>) -> f64 {
        let fam = self.fam;
        if fam.is_closed_form() {
            return fam.clip(self.f + kind.combine(self.s_epi, self.s_ale) * eps);
        }
        match kind {
            Uncertainty::Epistemic => fam.mean(self.f + self.s_epi * eps),
            Uncertainty::Aleatoric => plug_in.expect("plug-in pmf").quantile(u()),
            Uncertainty::Total => CountPmf::quantile_at(fam, self.f + self.s_epi * eps, u()),
        }
    }
}

impl ENNDistribution {
    fn element(&self, i: usize) -> Element<'_> {
        Element {
            fam: self.family_of(i),
            f: self.f.as_slice().expect("standard layout")[i],
            s_epi: self.s_epi.as_slice().expect("standard layout")[i],
            s_ale: self.s_ale.as_slice().expect("standard layout")[i],
        }
    }

    pub fn sample(
        &self,
        num_samples: usize,
        seed: u64,
        kind: Uncertainty,
        clip: Option<f64>,
    ) -> Result<ArrayD<f64>, ENNError> {
        let eps = normals(self.len() * num_samples, seed, clip);
        let mut uniform = StdRng::seed_from_u64(seed ^ COUNT_STREAM);
        let mut u = || uniform.random::<f64>();
        let mut out = vec![0.0; eps.len()];
        for i in 0..self.len() {
            let el = self.element(i);
            let plug_in = (!el.fam.is_closed_form() && kind == Uncertainty::Aleatoric)
                .then(|| CountPmf::at(el.fam, el.f));
            for s in 0..num_samples {
                let flat = i * num_samples + s;
                out[flat] = el.draw(kind, eps[flat], &mut u, plug_in.as_ref());
            }
        }
        let mut shape = self.shape().to_vec();
        shape.push(num_samples);
        Ok(ArrayD::from_shape_vec(shape, out).expect("shape"))
    }

    pub fn log_prob(&self, y: &ArrayViewD<f64>) -> Result<ArrayD<f64>, ENNError> {
        if y.shape() != self.shape() {
            return Err(ENNError::InvalidShape {
                expected: self.shape().to_vec(),
                got: y.shape().to_vec(),
            });
        }
        let mut out = Vec::with_capacity(self.len());
        for (i, &yi) in y.iter().enumerate() {
            let el = self.element(i);
            el.fam.check_y(yi)?;
            let (lo, hi) = el.fam.support();
            out.push(if el.fam.is_closed_form() {
                let sd = Uncertainty::Total.combine(el.s_epi, el.s_ale);
                censored_normal_logpdf(yi, el.f, sd, lo, hi)
            } else {
                predictive_log_pmf(el.fam, yi, el.f, el.s_epi)
            });
        }
        Ok(ArrayD::from_shape_vec(self.shape(), out).expect("shape"))
    }
}
