use ndarray::Array3;

use super::family::Likelihood;
use crate::normal_cdf::log_ndtr;

#[inline]
pub fn censored_normal_logpdf(y: f64, mu: f64, se: f64, a: f64, b: f64) -> f64 {
    if a.is_finite() && y <= a {
        return log_ndtr((a - mu) / se);
    }
    if b.is_finite() && y >= b {
        return log_ndtr((mu - b) / se);
    }
    let r = (y - mu) / se;
    -0.5 * (2.0 * std::f64::consts::PI).ln() - se.ln() - 0.5 * r * r
}

pub fn latent_draws_to_natural(draws: &mut Array3<f64>, families: &[Likelihood]) {
    if families.iter().all(|f| *f == Likelihood::Gaussian) {
        return;
    }
    for mut sample in draws.axis_iter_mut(ndarray::Axis(0)) {
        for mut row in sample.rows_mut() {
            for (v, fam) in row.iter_mut().zip(families) {
                *v = fam.mean(*v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn censored_logpdf_is_gaussian_inside_and_a_mass_on_the_bound() {
        let gauss = censored_normal_logpdf(0.5, 0.2, 0.3, 0.0, 1.0);
        let want = -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.3f64.ln() - 0.5;
        assert!((gauss - want).abs() < 1e-14);
        let at_zero = censored_normal_logpdf(0.0, 0.3, 0.3, 0.0, f64::INFINITY);
        assert!((at_zero - crate::normal_cdf::ndtr(-1.0).ln()).abs() < 1e-14);
        let at_one = censored_normal_logpdf(1.0, 0.7, 0.3, 0.0, 1.0);
        assert!((at_one - at_zero).abs() < 1e-14);
        assert!(censored_normal_logpdf(0.0, 30.0, 1.0, 0.0, 1.0).is_finite());
    }

    #[test]
    fn draws_are_clipped_or_inverse_linked_per_metric() {
        let fams = [
            Likelihood::Gaussian,
            Likelihood::censored(0.0, 1.0).unwrap(),
            Likelihood::Poisson,
        ];
        let mut d = Array3::from_elem((2, 1, 3), -0.5);
        latent_draws_to_natural(&mut d, &fams);
        for s in 0..2 {
            assert_eq!(d[[s, 0, 0]], -0.5);
            assert_eq!(d[[s, 0, 1]], 0.0);
            assert!((d[[s, 0, 2]] - (-0.5f64).exp()).abs() < 1e-15);
        }
    }
}
