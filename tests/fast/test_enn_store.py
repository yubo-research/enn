import numpy as np
import pytest

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams, PosteriorFlags
from evals.harness.work_dirs import fresh_work_dir


def _data(n, d, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, d))
    y = np.sin(6 * x[:, :1]) + 0.01 * rng.standard_normal((n, 1))
    return x, y


def test_the_store_type_option_is_gone(tmp_path):
    x, y = _data(10, 2)
    with pytest.raises(TypeError):
        EpistemicNearestNeighbors(x, y, work_dir=tmp_path / "w", store="LNN")
    assert not hasattr(EpistemicNearestNeighbors, "store")


@pytest.mark.parametrize("weighting", [False, True])
def test_lnn_store_honors_weighting_and_predicts(weighting):
    x, y = _data(4000, 3)
    model = EpistemicNearestNeighbors(
        x[:3500], y[:3500], work_dir=fresh_work_dir(), weighting=weighting
    )
    model.add(x[3500:], y[3500:])
    assert model.weighting == weighting
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    post = model.posterior(
        x[:20], params=params, flags=PosteriorFlags(observation_noise=True)
    )
    assert np.corrcoef(post.mu.ravel(), y[:20].ravel())[0, 1] > 0.9
    assert np.all(post.se > 0)
