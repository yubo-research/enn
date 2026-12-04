use super::family::Likelihood;
use super::quadrature::{predictive_log_pmf, GaussHermite};

const TAIL: f64 = 1e-18;
const UNIT_SD: f64 = 1e4;
const CELLS_PER_SD: f64 = 30.0;
const MAX_UNIT_CELLS: f64 = 200_001.0;

#[derive(Debug, Clone, PartialEq)]
enum Grid {
    Unit(f64),
    Edges(Vec<f64>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CountPmf {
    grid: Grid,
    pmf: Vec<f64>,
}

#[inline]
fn is_wide(family: &Likelihood, f: f64, mean: f64) -> bool {
    mean >= UNIT_SD * UNIT_SD && family.variance(f) >= UNIT_SD * UNIT_SD
}

fn wide_step(family: &Likelihood, f: f64, mean: f64) -> Option<f64> {
    is_wide(family, f, mean).then(|| local_width(family, mean, 0.0))
}

fn local_width(family: &Likelihood, y: f64, s: f64) -> f64 {
    let v = family.variance(family.link(y));
    ((v.sqrt() + s * v) / CELLS_PER_SD).floor().max(1.0)
}

fn walk_bounds(family: &Likelihood, f: f64, mean: f64, h: f64) -> (f64, f64) {
    let (_, top) = family.support();
    let mode = mean.floor().clamp(0.0, top);
    let peak = family.log_pmf(mode, f);
    let alive = |y: f64| family.log_pmf(y, f) - peak > TAIL.ln();
    let mut lo = mode;
    while lo > 0.0 && alive((lo - h).max(0.0)) {
        lo = (lo - h).max(0.0);
    }
    let mut hi = mode;
    while hi < top && alive((hi + h).min(top)) {
        hi = (hi + h).min(top);
    }
    (lo, hi)
}

struct Cells<W: Fn(f64) -> f64> {
    next: f64,
    hi: f64,
    top: f64,
    width: W,
}

impl<W: Fn(f64) -> f64> Iterator for Cells<W> {
    type Item = (f64, f64);

    fn next(&mut self) -> Option<(f64, f64)> {
        if self.next > self.hi {
            return None;
        }
        let b = self.next;
        self.next = (b + (self.width)(b)).min(self.top + 1.0);
        Some((b, self.next))
    }
}

fn midpoint(b: f64, e: f64) -> f64 {
    b + ((e - b - 1.0) * 0.5).floor()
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
    while if up { y < top } else { y > 0.0 } {
        let next = w * ratio(family, y, f, up);
        if next.is_nan() || next <= TAIL {
            break;
        }
        y += if up { 1.0 } else { -1.0 };
        w = next;
        mass += w;
    }
    (y, w, mass)
}

impl CountPmf {
    #[inline]
    pub fn quantile_at(family: &Likelihood, f: f64, q: f64) -> f64 {
        let mean = family.mean(f);
        if is_wide(family, f, mean) {
            return Self::wide_quantile_at(family, f, q);
        }
        let (_, top) = family.support();
        let mode = mean.floor().clamp(0.0, top);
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

    #[cold]
    #[inline(never)]
    fn wide_quantile_at(family: &Likelihood, f: f64, q: f64) -> f64 {
        Self::at(family, f).quantile(q)
    }

    fn tabulate(
        family: &Likelihood,
        (lo, hi): (f64, f64),
        width: Option<impl Fn(f64) -> f64>,
        mass: impl Fn(f64) -> f64,
        q_max: f64,
    ) -> Self {
        let cells = if width.is_none() { (hi - lo) as usize + 1 } else { 0 };
        let (mut pmf, mut cum) = (Vec::with_capacity(cells), 0.0);
        let mut push = |p: f64| {
            pmf.push(p);
            cum += p;
            cum >= q_max
        };
        let Some(width) = width else {
            for i in 0..cells {
                if push(mass(lo + i as f64)) {
                    break;
                }
            }
            return Self { grid: Grid::Unit(lo), pmf };
        };
        let top = family.support().1;
        let mut edges = vec![lo];
        for (b, e) in (Cells { next: lo, hi, top, width }) {
            edges.push(e);
            if push((e - b) * mass(midpoint(b, e))) {
                break;
            }
        }
        Self { grid: Grid::Edges(edges), pmf }
    }

    pub fn at(family: &Likelihood, f: f64) -> Self {
        let mean = family.mean(f);
        let step = wide_step(family, f, mean);
        let (lo, hi) = walk_bounds(family, f, mean, step.unwrap_or(1.0));
        let mass = |y: f64| family.log_pmf(y, f).exp();
        let mut out = match step {
            None => Self { grid: Grid::Unit(lo), pmf: (0..=(hi - lo) as usize).map(|i| mass(lo + i as f64)).collect() },
            Some(_) => Self::tabulate(family, (lo, hi), Some(|y| local_width(family, y, 0.0)), mass, f64::INFINITY),
        };
        let total: f64 = out.pmf.iter().sum();
        if total > 0.0 && total.is_finite() {
            out.pmf.iter_mut().for_each(|p| *p /= total);
        }
        out
    }

    pub fn mixture(family: &Likelihood, f: f64, s: f64, q_max: f64) -> Self {
        if s <= 0.0 {
            return Self::at(family, f);
        }
        let gh = GaussHermite::shared();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for z in &gh.z {
            let (g, mean) = (f + s * z, family.mean(f + s * z));
            let (a, b) = walk_bounds(family, g, mean, wide_step(family, g, mean).unwrap_or(1.0));
            lo = lo.min(a);
            hi = hi.max(b);
        }
        let width = (hi - lo + 1.0 > MAX_UNIT_CELLS).then_some(|y: f64| local_width(family, y, s));
        Self::tabulate(family, (lo, hi), width, |y| predictive_log_pmf(family, y, f, s).exp(), q_max)
    }

    pub fn quantile(&self, q: f64) -> f64 {
        let edges = match &self.grid {
            Grid::Unit(start) => return unit_quantile(*start, &self.pmf, q),
            Grid::Edges(edges) => edges,
        };
        let mut cum = 0.0;
        for (i, p) in self.pmf.iter().enumerate() {
            let before = cum;
            cum += p;
            if cum >= q {
                return within(edges[i], edges[i + 1], (q - before) / p);
            }
        }
        match self.pmf.len() {
            0 => edges[0],
            n => edges[n] - 1.0,
        }
    }

    pub fn prob(&self, y: f64) -> f64 {
        let (i, width) = match &self.grid {
            Grid::Unit(start) => (y - start, 1.0),
            Grid::Edges(edges) => match edges.partition_point(|&e| e <= y) {
                0 => return 0.0,
                i => ((i - 1) as f64, edges.get(i).map_or(1.0, |e| e - edges[i - 1])),
            },
        };
        if i < 0.0 || i >= self.pmf.len() as f64 {
            return 0.0;
        }
        self.pmf[i as usize] / width
    }
}

fn unit_quantile(start: f64, pmf: &[f64], q: f64) -> f64 {
    let mut cum = 0.0;
    for (i, p) in pmf.iter().enumerate() {
        cum += p;
        if cum >= q {
            return start + i as f64;
        }
    }
    start + pmf.len().saturating_sub(1) as f64
}

fn within(b: f64, e: f64, frac: f64) -> f64 {
    b + (frac * (e - b)).floor().max(0.0).min(e - b - 1.0)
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

    fn normal_quantile(mean: f64, sd: f64, skew: f64, z: f64) -> f64 {
        mean + sd * z + skew * (z * z - 1.0) / 6.0
    }

    #[test]
    fn large_count_quantiles_match_the_normal_approximation() {
        let z = 1.959_963_984_540_054;
        for (mu, tol) in [(1e8, 1e-3), (1e9, 1e-3), (1e10, 1e-3), (1e12, 1e-3), (1e13, 1e-2)] {
            let (fam, f) = (Likelihood::Poisson, f64::ln(mu));
            let (mean, sd) = (fam.mean(f), fam.variance(f).sqrt());
            let pmf = CountPmf::at(&fam, f);
            assert!(pmf.pmf.len() < 2000, "mu={mu}: {} cells", pmf.pmf.len());
            for zq in [-z, z] {
                let q = crate::normal_cdf::ndtr(zq);
                let want = normal_quantile(mean, sd, 1.0, zq);
                for got in [pmf.quantile(q), CountPmf::quantile_at(&fam, f, q)] {
                    assert!((got - want).abs() < tol * sd + 1.0, "mu={mu} q={q}: {got} vs {want}");
                }
            }
        }
        let (fam, n) = (Likelihood::Binomial { num_trials: 4_000_000_000 }, 4e9_f64);
        let sd = (0.25 * n).sqrt();
        let got = CountPmf::quantile_at(&fam, 0.0, 0.975);
        assert!((got - (0.5 * n + z * sd)).abs() < 1e-3 * sd, "binomial: {got}");
    }

    #[test]
    fn strided_pmf_sums_to_one_and_spreads_the_mass_evenly() {
        let (fam, f) = (Likelihood::Poisson, f64::ln(1e10));
        let pmf = CountPmf::at(&fam, f);
        let total: f64 = pmf.pmf.iter().sum();
        assert!((total - 1.0).abs() < 1e-12);
        let y = 1e10_f64;
        let want = fam.log_pmf(y, f).exp();
        assert!((pmf.prob(y) / want - 1.0).abs() < 1e-3, "{} vs {want}", pmf.prob(y));
        assert_eq!(pmf.prob(-1.0), 0.0);
    }

    #[test]
    fn large_count_mixture_follows_the_latent_spread() {
        let (fam, f) = (Likelihood::Poisson, f64::ln(1e10));
        let plug = CountPmf::at(&fam, f);
        let sharp = CountPmf::mixture(&fam, f, 1e-9, 0.975);
        let sd = 1e5;
        assert!((sharp.quantile(0.975) - plug.quantile(0.975)).abs() < 1e-2 * sd);
        let mix = CountPmf::mixture(&fam, f, 0.1, 0.975);
        let want = (f + 1.959_963_984_540_054 * 0.1).exp();
        let got = mix.quantile(0.975);
        assert!((got / want - 1.0).abs() < 1e-2, "{got} vs {want}");
    }
}
