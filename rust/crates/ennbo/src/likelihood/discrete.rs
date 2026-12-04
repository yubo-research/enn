use super::family::Likelihood;
use super::quadrature::{predictive_log_pmf, GaussHermite};

const TAIL: f64 = 1e-18;
const MAX_WALK: usize = 100_000;

#[derive(Debug, Clone, PartialEq)]
pub struct CountPmf {
    start: f64,
    pmf: Vec<f64>,
}

fn walk_bounds(family: &Likelihood, f: f64) -> (f64, f64) {
    let (_, top) = family.support();
    let mode = family.mean(f).floor().clamp(0.0, top);
    let peak = family.log_pmf(mode, f);
    let alive = |y: f64| family.log_pmf(y, f) - peak > TAIL.ln();
    let mut lo = mode;
    let mut steps = 0;
    while lo > 0.0 && steps < MAX_WALK && alive(lo - 1.0) {
        lo -= 1.0;
        steps += 1;
    }
    let mut hi = mode;
    steps = 0;
    while hi < top && steps < MAX_WALK && alive(hi + 1.0) {
        hi += 1.0;
        steps += 1;
    }
    (lo, hi)
}

fn ratio(family: &Likelihood, y: f64, f: f64, up: bool) -> f64 {
    match (*family, up) {
        (Likelihood::Poisson, true) => family.mean(f) / (y + 1.0),
        (Likelihood::Poisson, false) => y / family.mean(f),
        (Likelihood::Binomial { num_trials }, true) => (f64::from(num_trials) - y) / (y + 1.0) * f.exp(),
        (Likelihood::Binomial { num_trials }, false) => y / (f64::from(num_trials) - y + 1.0) * (-f).exp(),
        _ => 0.0,
    }
}

fn tail_walk(family: &Likelihood, f: f64, mode: f64, up: bool) -> (f64, f64, f64) {
    let (_, top) = family.support();
    let (mut y, mut w, mut mass) = (mode, 1.0, 0.0);
    let mut steps = 0;
    while (if up { y < top } else { y > 0.0 }) && steps < MAX_WALK {
        let next = w * ratio(family, y, f, up);
        if next.is_nan() || next <= TAIL {
            break;
        }
        y += if up { 1.0 } else { -1.0 };
        w = next;
        mass += w;
        steps += 1;
    }
    (y, w, mass)
}

impl CountPmf {
    pub fn quantile_at(family: &Likelihood, f: f64, q: f64) -> f64 {
        let (_, top) = family.support();
        let mode = family.mean(f).floor().clamp(0.0, top);
        let (lo, w_lo, below) = tail_walk(family, f, mode, false);
        let (hi, _, above) = tail_walk(family, f, mode, true);
        let target = q * (below + 1.0 + above);
        let (mut y, mut w, mut cum) = (lo, w_lo, w_lo);
        while cum < target && y < hi {
            w *= ratio(family, y, f, true);
            y += 1.0;
            cum += w;
        }
        y
    }

    fn normalized(start: f64, mut pmf: Vec<f64>) -> Self {
        let total: f64 = pmf.iter().sum();
        if total > 0.0 && total.is_finite() {
            pmf.iter_mut().for_each(|p| *p /= total);
        }
        Self { start, pmf }
    }

    pub fn at(family: &Likelihood, f: f64) -> Self {
        let (lo, hi) = walk_bounds(family, f);
        let pmf = (0..=(hi - lo) as usize)
            .map(|i| family.log_pmf(lo + i as f64, f).exp())
            .collect();
        Self::normalized(lo, pmf)
    }

    pub fn mixture(family: &Likelihood, f: f64, s: f64, q_max: f64) -> Self {
        if s <= 0.0 {
            return Self::at(family, f);
        }
        let gh = GaussHermite::shared();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for z in &gh.z {
            let (a, b) = walk_bounds(family, f + s * z);
            lo = lo.min(a);
            hi = hi.max(b);
        }
        let len = ((hi - lo) as usize).min(2 * MAX_WALK) + 1;
        let (mut pmf, mut cum) = (Vec::new(), 0.0);
        for i in 0..len {
            let p = predictive_log_pmf(family, lo + i as f64, f, s).exp();
            pmf.push(p);
            cum += p;
            if cum >= q_max {
                break;
            }
        }
        Self { start: lo, pmf }
    }

    pub fn quantile(&self, q: f64) -> f64 {
        let mut cum = 0.0;
        for (i, p) in self.pmf.iter().enumerate() {
            cum += p;
            if cum >= q {
                return self.start + i as f64;
            }
        }
        self.start + self.pmf.len().saturating_sub(1) as f64
    }

    pub fn prob(&self, y: f64) -> f64 {
        let i = y - self.start;
        if i < 0.0 || i >= self.pmf.len() as f64 {
            return 0.0;
        }
        self.pmf[i as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_pmf_matches_the_family_and_sums_to_one() {
        for (fam, f) in [
            (Likelihood::Poisson, 1.3),
            (Likelihood::Poisson, -3.0),
            (Likelihood::Binomial { num_trials: 10 }, 0.4),
            (Likelihood::bernoulli(), -2.0),
        ] {
            let pmf = CountPmf::at(&fam, f);
            let total: f64 = pmf.pmf.iter().sum();
            assert!((total - 1.0).abs() < 1e-12);
            for y in 0..5 {
                let y = y as f64;
                if fam.check_y(y).is_ok() {
                    assert!((pmf.prob(y) - fam.log_pmf(y, f).exp()).abs() < 1e-12, "{fam:?} {y}");
                }
            }
        }
    }

    #[test]
    fn quantile_at_matches_the_tabulated_pmf_quantile() {
        let fams = [Likelihood::Poisson, Likelihood::Binomial { num_trials: 10 }, Likelihood::bernoulli()];
        for fam in fams {
            for f in [-40.0, -6.0, -1.3, 0.0, 0.7, 2.6, 5.0, 12.0, 40.0] {
                let pmf = CountPmf::at(&fam, f);
                for i in 0..=50 {
                    let q = (f64::from(i) + 0.5) / 51.0;
                    let (got, want) = (CountPmf::quantile_at(&fam, f, q), pmf.quantile(q));
                    assert!((got - want).abs() <= 1e-9 * want.abs(), "{fam:?} f={f} q={q}: {got} vs {want}");
                }
            }
        }
    }

    #[test]
    fn quantiles_are_monotone_and_bracket_the_requested_mass() {
        let fam = Likelihood::Poisson;
        let pmf = CountPmf::at(&fam, 2.0);
        let mut last = -1.0;
        for q in [0.01, 0.1, 0.3, 0.5, 0.9, 0.99] {
            let y = pmf.quantile(q);
            assert!(y >= last);
            last = y;
            let below: f64 = (0..y as usize).map(|v| pmf.prob(v as f64)).sum();
            assert!(below < q && below + pmf.prob(y) >= q - 1e-12, "q={q} y={y}");
        }
    }

    #[test]
    fn mixture_is_wider_than_the_plug_in_and_collapses_when_certain() {
        let fam = Likelihood::Poisson;
        let plug = CountPmf::at(&fam, 1.5);
        let mix = CountPmf::mixture(&fam, 1.5, 0.6, 0.975);
        assert!(mix.quantile(0.975) > plug.quantile(0.975));
        assert!(mix.quantile(0.025) <= plug.quantile(0.025));
        let sharp = CountPmf::mixture(&fam, 1.5, 1e-9, 1.0);
        for y in 0..10 {
            assert!((sharp.prob(y as f64) - plug.prob(y as f64)).abs() < 1e-8);
        }
        assert_eq!(CountPmf::mixture(&fam, 1.5, 0.0, 1.0), plug);
    }

    #[test]
    fn mixture_quantiles_match_the_latent_quantiles_when_the_latent_se_is_large() {
        // With s = 10 the latent spread dominates the Poisson noise, so the predictive
        // quantiles sit near exp(f ± 1.96 s); the old 15-node mixture put them elsewhere.
        let (fam, f, s) = (Likelihood::Poisson, -13.8, 10.0);
        let mix = CountPmf::mixture(&fam, f, s, 0.975);
        assert_eq!(mix.quantile(0.025), 0.0);
        let hi = mix.quantile(0.975);
        let latent_hi = (f + 1.96 * s).exp();
        assert!(hi > 0.5 * latent_hi && hi < 2.0 * latent_hi, "hi {hi} vs {latent_hi}");
        assert!(mix.pmf.len() < 1000, "tabulated {} values", mix.pmf.len());
    }
}
