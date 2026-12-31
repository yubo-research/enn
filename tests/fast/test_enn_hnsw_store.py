import numpy as np
import pytest

import enn
from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams

K = 10
PARAMS = ENNParams(
    k_num_neighbors=K, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
)
NUM_ROWS, NUM_DIM = 2000, 6


def _data(n, seed):
    x = np.random.default_rng(seed).random((n, NUM_DIM))
    return x, np.sin(6 * x[:, :1]) + 0.1 * x[:, 1:2]


def _grown(store, x, y, weighting):
    model = EpistemicNearestNeighbors(
        x[:50], y[:50], backing_store=store, weighting=weighting
    )
    for i in range(50, len(x), 10):
        model.add(x[i : i + 10], y[i : i + 10])
    model.replace_rows([3], [[9.0]])
    return model


@pytest.mark.parametrize("weighting", [False, True])
def test_hnsw_finds_nearly_all_neighbors_and_predicts_like_flat(weighting):
    x, y = _data(NUM_ROWS, 0)
    q, _ = _data(200, 1)
    hnsw, flat = (_grown(store, x, y, weighting) for store in ("hnsw", "flat"))
    assert (hnsw.backing_store, len(hnsw)) == ("hnsw", NUM_ROWS)
    np.testing.assert_array_equal(hnsw._x_scale, flat._x_scale)
    if weighting:
        assert np.ptp(flat._x_scale) > 0, "the test needs a learned metric"
    pairs = zip(hnsw.neighbors(q, K), flat.neighbors(q, K), strict=True)
    recall = np.mean([len(set(a) & set(b)) / K for a, b in pairs])
    assert recall > 0.95
    got, want = (m.posterior(q, params=PARAMS) for m in (hnsw, flat))
    assert np.sqrt(np.mean((got.mu - want.mu) ** 2)) < 0.03 * np.std(want.mu)


def test_the_optimizer_runs_on_hnsw():
    optimizer = enn.create_optimizer(
        bounds=np.array([[0.0, 1.0], [-1.0, 1.0]]),
        config=enn.turbo_enn_config(
            enn=enn.ENNSurrogateConfig(k=3, weighting=True, backing_store="hnsw"),
            num_init=4,
        ),
        seed=3,
    )
    for _ in range(60):
        x = optimizer.ask(2)
        optimizer.tell(x, -np.sum((x - 0.3) ** 2, axis=1, keepdims=True))
    assert np.max(optimizer.best_y) > -0.01
