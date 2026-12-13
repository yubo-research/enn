from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from enn.enn.likelihood import Bernoulli, Binomial, Poisson
from evals.harness import metric_12d
from evals.harness.metric_12d import Metric12dConfig
from evals.harness.metric_12d_results import CheckpointSummary
from ops.qa import bounds_label, censored_family

N_GRID: tuple[int, ...] = (1, 3, 10, 30, 100, 300, 1000, 3000, 10000)
SHORT_CONFIG = Metric12dConfig(
    n_grid=N_GRID,
    num_test=1000,
    num_seeds=1,
    num_fit_candidates=16,
    num_fit_samples=32,
)
MODELS: tuple[str, ...] = ("bpann_disk",)
NUM_DIM = 2
LATENT_FREQ = 2.0 * np.pi

PROB_MIN = 0.1
PROB_SPAN = 0.8
BETA_CONCENTRATION = 10.0
BINOMIAL_TRIALS = 10
UNIFORM_WIDTH = 0.5
TRUNCNORM_TWO_SIDED_SD = 0.3
TRUNCNORM_ONE_SIDED_SD = 1.0
POISSON_RATE_MIN = 1.0
POISSON_RATE_SPAN = 4.0
SCALE_MIN = 0.5
GAMMA_SHAPE = 2.0
LOGNORMAL_SIGMA = 0.5
PARETO_SCALE = 1.0
PARETO_SHAPE_MIN = 2.5
PARETO_SHAPE_SPAN = 2.0

Sampler = Callable[[np.ndarray, np.random.Generator], np.ndarray]


@dataclass(frozen=True)
class BoundedDGP:
    name: str
    sample: Sampler
    lo: float
    hi: float
    count_family: object = None

    @property
    def censored(self):
        return censored_family(self.lo, self.hi)

    def family(self, kind: str):
        if kind == "censored":
            return self.censored
        if kind == "count" and self.count_family is not None:
            return self.count_family
        raise ValueError(f"dgp {self.name!r} has no {kind!r} family")

    def mirrored(self) -> BoundedDGP:
        sample = self.sample
        return BoundedDGP(self.name, lambda u, rng: -sample(u, rng), -self.hi, -self.lo)


def latent_u(x: np.ndarray) -> np.ndarray:
    f = np.sin(LATENT_FREQ * x[:, 0]) + np.sin(LATENT_FREQ * x[:, 1])
    return (f + 2.0) / 4.0


def _prob(u: np.ndarray) -> np.ndarray:
    return PROB_MIN + PROB_SPAN * u


def _truncnorm(
    mean: np.ndarray, sd: float, lo: float, hi: float, rng: np.random.Generator
) -> np.ndarray:
    from scipy.stats import truncnorm

    a, b = (lo - mean) / sd, (hi - mean) / sd
    return truncnorm.rvs(a, b, loc=mean, scale=sd, random_state=rng)


def _uniform(u, rng):
    return UNIFORM_WIDTH * (u + rng.random(u.shape))


def _beta(u, rng):
    p = _prob(u)
    return rng.beta(BETA_CONCENTRATION * p, BETA_CONCENTRATION * (1.0 - p))


def _triangular(u, rng):
    return rng.triangular(0.0, u, 1.0)


def _bernoulli(u, rng):
    return (rng.random(u.shape) < _prob(u)).astype(float)


def _binomial(u, rng):
    return rng.binomial(BINOMIAL_TRIALS, _prob(u)).astype(float)


def _truncnorm_two_sided(u, rng):
    return _truncnorm(u, TRUNCNORM_TWO_SIDED_SD, 0.0, 1.0, rng)


def _poisson(u, rng):
    return rng.poisson(POISSON_RATE_MIN + POISSON_RATE_SPAN * u).astype(float)


def _exponential(u, rng):
    return rng.exponential(SCALE_MIN + u)


def _gamma(u, rng):
    return rng.gamma(GAMMA_SHAPE, SCALE_MIN + u)


def _lognormal(u, rng):
    return rng.lognormal(u, LOGNORMAL_SIGMA)


def _pareto(u, rng):
    shape = PARETO_SHAPE_MIN + PARETO_SHAPE_SPAN * u
    return PARETO_SCALE * (1.0 + rng.pareto(shape))


def _truncnorm_one_sided(u, rng):
    return _truncnorm(2.0 * u - 1.0, TRUNCNORM_ONE_SIDED_SD, 0.0, np.inf, rng)


TWO_SIDED: tuple[BoundedDGP, ...] = (
    BoundedDGP("uniform", _uniform, 0.0, 1.0),
    BoundedDGP("beta", _beta, 0.0, 1.0),
    BoundedDGP("triangular", _triangular, 0.0, 1.0),
    BoundedDGP("bernoulli", _bernoulli, 0.0, 1.0, Bernoulli()),
    BoundedDGP("binomial", _binomial, 0.0, float(BINOMIAL_TRIALS), Binomial(BINOMIAL_TRIALS)),
    BoundedDGP("truncnorm_two_sided", _truncnorm_two_sided, 0.0, 1.0),
)
ONE_SIDED: tuple[BoundedDGP, ...] = (
    BoundedDGP("poisson", _poisson, 0.0, np.inf, Poisson()),
    BoundedDGP("exponential", _exponential, 0.0, np.inf),
    BoundedDGP("gamma", _gamma, 0.0, np.inf),
    BoundedDGP("lognormal", _lognormal, 0.0, np.inf),
    BoundedDGP("pareto", _pareto, PARETO_SCALE, np.inf),
    BoundedDGP("truncnorm_one_sided", _truncnorm_one_sided, 0.0, np.inf),
)


def _all_dgps() -> dict[str, BoundedDGP]:
    dgps = {d.name: d for d in TWO_SIDED}
    for d in ONE_SIDED:
        dgps[f"{d.name}_lower"] = d
        dgps[f"{d.name}_upper"] = d.mirrored()
    return dgps


DGPS: dict[str, BoundedDGP] = _all_dgps()


def make_data_fn(dgp: BoundedDGP) -> metric_12d.DataFn:
    def make_data(
        num_obs: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        x = rng.random((num_obs, NUM_DIM))
        y = dgp.sample(latent_u(x), rng)
        return x, np.asarray(y, dtype=float).reshape(-1, 1)

    return make_data


def run_bounded(
    name: str,
    config: Metric12dConfig = SHORT_CONFIG,
    models: tuple[str, ...] = MODELS,
    family: str = "censored",
) -> list[CheckpointSummary]:
    dgp = DGPS[name]
    fam = dgp.family(family)
    label = bounds_label(dgp.lo, dgp.hi) if family == "censored" else repr(fam)
    print(f"dgp={name} family={label}", flush=True)
    return metric_12d.run_eval(
        config,
        models=models,
        data=make_data_fn(dgp),
        problem=f"{name}_{family}",
        families=fam,
    )
