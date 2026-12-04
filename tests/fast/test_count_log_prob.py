"""Count-family `log_prob` must agree with the model's own sampler when the latent SE is large.

All-zero (or all-n) training data leave the latent standard error near its prior value, about 10.
A fixed Gauss-Hermite rule centred at the latent mean then misses the narrow likelihood bump
and gave P(y=1) = 7.5e-4 where the sampler (and the exact integral) gives 1.7e-2.
"""

from __future__ import annotations

import numpy as np
import pytest

from enn import Binomial, EpistemicNearestNeighbors, Poisson
from enn.enn.enn_params import ENNParams
from evals.harness.work_dirs import fresh_work_dir

PARAMS = ENNParams(
    k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.3
)


@pytest.mark.parametrize(
    ("family", "y_train", "y_query"),
    [(Poisson(), 0.0, 1.0), (Binomial(1000), 1000.0, 999.0)],
)
def test_log_prob_matches_sample_frequency_when_latent_se_is_large(
    family, y_train, y_query
):
    rng = np.random.default_rng(0)
    x = rng.random((100, 2))
    model = EpistemicNearestNeighbors(
        x, np.full((100, 1), y_train), families=family, work_dir=fresh_work_dir()
    )
    post = model.posterior(rng.random((1, 2)), params=PARAMS)
    assert float(post.latent_se()[0, 0]) > 5.0
    p_model = float(np.exp(post.log_prob(np.array([[y_query]]))[0, 0]))
    draws = np.asarray(post.sample(200_000, seed=1)).ravel()
    p_sample = float(np.mean(draws == y_query))
    assert p_model == pytest.approx(p_sample, rel=0.1)


def test_far_counts_keep_a_finite_log_prob():
    rng = np.random.default_rng(0)
    x = rng.random((100, 2))
    model = EpistemicNearestNeighbors(
        x, np.zeros((100, 1)), families=Poisson(), work_dir=fresh_work_dir()
    )
    post = model.posterior(rng.random((1, 2)), params=PARAMS)
    lp = post.log_prob(np.array([[1000.0]]))
    assert np.isfinite(lp).all()
    assert float(np.exp(lp[0, 0])) > 1e-7
