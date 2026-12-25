import numpy as np
import pytest

from enn.enn.count_families import Bernoulli
from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams

PARAMS = ENNParams(
    k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
)


def _posterior(model, x):
    post = model.posterior(x, params=PARAMS)
    return np.concatenate([post.mu, post.se])


@pytest.mark.parametrize("backing_store", ["lsm", "diskann"])
@pytest.mark.parametrize("n", [100, 200])
def test_replaced_rows_match_a_store_built_with_the_new_values(
    tmp_path, backing_store, n
):
    rng = np.random.default_rng(0)
    x, old, new = rng.random((n, 400)), rng.random((n, 2)), rng.random((n, 2))
    yvar = 0.1 * rng.random((n, 2))
    rows = np.array([n - 1, 0, 7])
    y = old.copy()
    y[rows] = new[rows]
    built, model = (
        EpistemicNearestNeighbors(
            x, v, yvar, work_dir=tmp_path / name, backing_store=backing_store
        )
        for name, v in (("built", y), ("replaced", old))
    )
    model.replace_rows(rows, new[rows], yvar[rows])
    expected = _posterior(built, x[rows])
    np.testing.assert_allclose(_posterior(model, x[rows]), expected, rtol=1e-9)
    del model
    reopened = EpistemicNearestNeighbors.open(tmp_path / "replaced")
    np.testing.assert_allclose(_posterior(reopened, x[rows]), expected, rtol=1e-9)


def test_trials_are_stored_replaced_and_checked(tmp_path):
    empty = np.zeros((0, 1))
    model = EpistemicNearestNeighbors(
        empty, empty, work_dir=tmp_path / "w", families=Bernoulli()
    )
    model.add([[0.1], [0.9]], [[3.0], [1.0]], num_trials=np.array([10, 4]))
    model.add([[0.5]], [[1.0]])
    assert [model.row_trials(i) for i in range(3)] == [10, 4, 1]
    with pytest.raises(ValueError, match="outside the support of 4 trial"):
        model.replace_rows([1], [[5.0]])
    model.replace_rows([1], [[5.0]], num_trials=[6])
    assert model.row_trials(1) == 6
    assert model.train_rows_at([1])[1] == 5.0
