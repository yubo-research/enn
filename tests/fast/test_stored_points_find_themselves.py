import numpy as np
from enn_helpers import enn_all_train_rows

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams
from evals.harness.work_dirs import fresh_work_dir

# bugs.md Bugs 2 and 5: above the exact-scan size the index search is budgeted, and a stored point must still be
# found at distance 0. Both stores below are larger than exact_scan_rows(D) (17,066 rows at D = 3).

_PARAMS = ENNParams(
    k_num_neighbors=1, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
)


def _grid_store():
    rng = np.random.default_rng(11)
    x = rng.integers(0, 3, size=(20_000, 3)).astype(float)
    y = np.sin(x @ np.array([[1.0], [3.0], [9.0]]))
    return EpistemicNearestNeighbors(x, y, work_dir=fresh_work_dir()), x, y


def test_every_stored_grid_point_gets_an_exact_copy_as_nearest_neighbour_and_its_own_value():
    model, x, y = _grid_store()
    points = np.unique(x, axis=0)
    got = x[model.neighbors(points, 1)[:, 0]]
    wrong = [
        (p.tolist(), g.tolist())
        for p, g in zip(points, got)
        if not np.array_equal(p, g)
    ]
    assert not wrong, (
        f"{len(wrong)} of {len(points)} grid points got a 1-NN at another point: {wrong[:3]}"
    )
    _, y_all, _ = enn_all_train_rows(model)
    w, t, c = 1.0 / (1e-9 + 0.1), 0.01, float(np.mean(y_all))
    y_at = np.sin(points @ np.array([[1.0], [3.0], [9.0]]))
    mu = model.posterior(points, params=_PARAMS).mu
    np.testing.assert_allclose(mu, (w * y_at + t * c) / (w + t), rtol=1e-9, atol=1e-12)
    assert y.shape[0] == len(model)


def test_every_row_of_a_one_dimensional_store_grown_by_small_adds_is_its_own_nearest_neighbour():
    x = np.random.default_rng(23).random((60_000, 1))
    model = EpistemicNearestNeighbors(x[:300], x[:300], work_dir=fresh_work_dir())
    for start in range(300, len(x), 300):
        model.add(x[start : start + 300], x[start : start + 300])
    probes = np.arange(0, len(x), 7)
    got = model.neighbors(x[probes], 1)[:, 0]
    missed = probes[x[got, 0] != x[probes, 0]]
    assert missed.size == 0, (
        f"{missed.size} of {probes.size} stored rows got a 1-NN at another point: {missed[:5]}"
    )
