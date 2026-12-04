"""Count-family bounds and samples must keep their full spread when the count is large.

The count pmf used to be built by unit steps from the mode, capped at 100,000 steps. A Poisson
with mean 1e10 has sd 1e5, so the tails were cut off and the bounds and samples were too narrow.
"""

from __future__ import annotations

import numpy as np
import pytest

from enn import EpistemicNearestNeighbors, Poisson
from enn.enn.enn_params import ENNParams
from evals.harness.work_dirs import fresh_work_dir

PARAMS = ENNParams(
    k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.3
)
Z95 = 1.959964


def _posterior(rate: float):
    rng = np.random.default_rng(0)
    x = rng.random((200, 2))
    y = rng.poisson(rate, (200, 1)).astype(float)
    model = EpistemicNearestNeighbors(
        x, y, families=Poisson(), work_dir=fresh_work_dir()
    )
    return model.posterior(rng.random((1, 2)), params=PARAMS)


@pytest.mark.parametrize("rate", [1e6, 1e10])
def test_aleatoric_bounds_match_poisson_quantiles_for_large_counts(rate):
    post = _posterior(rate)
    mu = float(post.mean()[0, 0])
    lo, hi = post.confidence_bounds(0.95, "aleatoric")
    half_width = Z95 * np.sqrt(mu)
    assert float(hi[0, 0]) - mu == pytest.approx(half_width, rel=0.01)
    assert mu - float(lo[0, 0]) == pytest.approx(half_width, rel=0.01)


@pytest.mark.parametrize("rate", [1e6, 1e10])
def test_aleatoric_samples_have_poisson_spread_for_large_counts(rate):
    post = _posterior(rate)
    mu = float(post.mean()[0, 0])
    draws = np.asarray(post.sample(20_000, seed=3, kind="aleatoric")).ravel()
    assert draws.std() == pytest.approx(np.sqrt(mu), rel=0.05)


@pytest.mark.parametrize("rate", [1e6, 1e10])
def test_total_bounds_and_samples_match_the_predictive_for_large_counts(rate):
    post = _posterior(rate)
    f = float(post.latent_mean()[0, 0])
    s = float(post.latent_se("epistemic")[0, 0])
    rng = np.random.default_rng(1)
    reference = rng.poisson(np.exp(f + s * rng.standard_normal(100_000)))
    lo, hi = post.confidence_bounds(0.95, "total")
    inside = (reference >= float(lo[0, 0])) & (reference <= float(hi[0, 0]))
    assert inside.mean() == pytest.approx(0.95, abs=0.01)
    draws = np.asarray(post.sample(10_000, seed=4, kind="total")).ravel()
    assert draws.std() == pytest.approx(reference.std(), rel=0.05)
