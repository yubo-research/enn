from __future__ import annotations

import numpy as np
import pytest
from enn_helpers import enn_all_train_rows

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams
from evals.harness.work_dirs import fresh_work_dir


def _assert_added_row_dominates(enn, mu) -> None:
    """k=1 query on the added row (y=30): mu = (w 30 + t c) / (w + t), w = 1/(1e-9 + 0.1), t = 0.01."""
    _, y_all, _ = enn_all_train_rows(enn)
    w, t, c = 1.0 / (1e-9 + 0.1), 0.01, float(np.mean(y_all))
    np.testing.assert_allclose(mu, [[(w * 30.0 + t * c) / (w + t)]], rtol=1e-12)


@pytest.mark.parametrize("weighting", [False, True])
def test_add_rejects_wrong_output_width_without_mutating_model(weighting):
    train_x = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=float)
    train_y = np.array([[0.0], [10.0]], dtype=float)
    enn = EpistemicNearestNeighbors(
        train_x,
        train_y,
        weighting=weighting,
        work_dir=fresh_work_dir(),
    )

    with pytest.raises(ValueError):
        enn.add(np.array([[20.0, 0.0]], dtype=float), np.array([[20.0, 200.0]]))

    assert len(enn) == 2
    x_at, y_at, _ = enn_all_train_rows(enn)
    np.testing.assert_allclose(x_at, train_x)
    np.testing.assert_allclose(y_at, train_y)

    if weighting:
        enn.add(np.array([[30.0, 0.0]], dtype=float), np.array([[30.0]], dtype=float))
        assert len(enn) == 3
        x_at, y_at, _ = enn_all_train_rows(enn)
        assert x_at.shape[0] == y_at.shape[0]

        params = ENNParams(
            k_num_neighbors=1,
            epistemic_variance_scale=1.0,
            aleatoric_variance_scale=0.1,
        )
        out = enn.posterior(np.array([[30.0, 0.0]], dtype=float), params=params)
        _assert_added_row_dominates(enn, out.mu)
        return

    enn.add(np.array([[30.0, 0.0]], dtype=float), np.array([[30.0]], dtype=float))
    assert len(enn) == 3
    x_at, y_at, _ = enn_all_train_rows(enn)
    assert x_at.shape[0] == y_at.shape[0]

    params = ENNParams(
        k_num_neighbors=1,
        epistemic_variance_scale=1.0,
        aleatoric_variance_scale=0.1,
    )
    out = enn.posterior(np.array([[30.0, 0.0]], dtype=float), params=params)
    _assert_added_row_dominates(enn, out.mu)


@pytest.mark.parametrize("weighting", [False, True])
def test_add_first_observations_can_initialize_yvar_on_empty_model(weighting):
    empty_x = np.empty((0, 2), dtype=float)
    empty_y = np.empty((0, 1), dtype=float)
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=float)
    y = np.array([[10.0], [20.0]], dtype=float)
    yvar = np.array([[0.1], [0.2]], dtype=float)

    incremental = EpistemicNearestNeighbors(
        empty_x,
        empty_y,
        weighting=weighting,
        work_dir=fresh_work_dir(),
    )
    incremental.add(x, y, yvar)
    fresh = EpistemicNearestNeighbors(
        x, y, yvar, weighting=weighting, work_dir=fresh_work_dir()
    )

    assert len(incremental) == len(fresh) == 2
    inc_x, inc_y, inc_yvar = enn_all_train_rows(incremental)
    fresh_x, fresh_y, fresh_yvar = enn_all_train_rows(fresh)
    np.testing.assert_allclose(inc_x, fresh_x)
    np.testing.assert_allclose(inc_y, fresh_y)
    np.testing.assert_allclose(inc_yvar, fresh_yvar)


@pytest.mark.parametrize("weighting", [False, True])
def test_zero_row_add_does_not_change_empty_model_yvar_contract(weighting):
    empty_x = np.empty((0, 2), dtype=float)
    empty_y = np.empty((0, 1), dtype=float)
    empty_yvar = np.empty((0, 1), dtype=float)
    x = np.array([[1.0, 2.0]], dtype=float)
    y = np.array([[10.0]], dtype=float)

    incremental = EpistemicNearestNeighbors(
        empty_x,
        empty_y,
        weighting=weighting,
        work_dir=fresh_work_dir(),
    )
    incremental.add(empty_x, empty_y, empty_yvar)

    assert len(incremental) == 0
    _, _, yvar = enn_all_train_rows(incremental)
    assert yvar is None

    incremental.add(x, y)
    fresh = EpistemicNearestNeighbors(
        x, y, weighting=weighting, work_dir=fresh_work_dir()
    )

    assert len(incremental) == len(fresh) == 1
    inc_x, inc_y, inc_yvar = enn_all_train_rows(incremental)
    fresh_x, fresh_y, _fresh_yvar = enn_all_train_rows(fresh)
    np.testing.assert_allclose(inc_x, fresh_x)
    np.testing.assert_allclose(inc_y, fresh_y)
    assert inc_yvar is None
