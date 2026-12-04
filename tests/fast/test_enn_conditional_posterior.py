from __future__ import annotations

import numpy as np
import pytest

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams, PosteriorFlags
from evals.harness.work_dirs import fresh_work_dir


def test_conditional_posterior_matches_posterior_when_no_whatifs():
    import conftest

    model, _train_x, _train_y, _train_yvar, rng = conftest.make_enn_model()
    x_test = rng.standard_normal((6, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    flags = PosteriorFlags(exclude_nearest=True)
    x_whatif = np.zeros((0, 3), dtype=float)
    y_whatif = np.zeros((0, 1), dtype=float)
    post = model.posterior(x_test, params=params, flags=flags)
    post_cond = model.conditional_posterior(
        x_whatif, y_whatif, x_test, params=params, flags=flags
    )
    assert np.allclose(post.mu, post_cond.mu)
    assert np.allclose(post.se, post_cond.se)


def test_conditional_posterior_includes_whatif_points_and_does_not_mutate_index():
    d = 3
    train_x = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=float)
    train_y = np.array([[0.0], [0.0]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar=None, work_dir=fresh_work_dir()
    )
    x_test = np.zeros((1, d), dtype=float)
    x_whatif = np.zeros((1, d), dtype=float)
    y_whatif = np.array([[5.0]], dtype=float)
    neighbors_before = model.neighbors(x_test, k=2, exclude_nearest=False)
    post_cond = model.conditional_posterior(
        x_whatif,
        y_whatif,
        x_test,
        params=ENNParams(
            k_num_neighbors=1,
            epistemic_variance_scale=1.0,
            aleatoric_variance_scale=0.0,
        ),
        flags=PosteriorFlags(exclude_nearest=False),
    )
    neighbors_after = model.neighbors(x_test, k=2, exclude_nearest=False)
    assert np.all(neighbors_before == neighbors_after)
    assert np.allclose(post_cond.mu, 5.0)


def test_conditional_posterior_exclude_nearest_drops_whatif_point():
    d = 3
    train_x = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=float)
    train_y = np.array([[1.0], [2.0]], dtype=float)
    train_yvar = 0.1 * np.ones_like(train_y)
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar=train_yvar, work_dir=fresh_work_dir()
    )
    x_test = np.zeros((1, d), dtype=float)
    x_whatif = np.zeros((1, d), dtype=float)
    y_whatif = np.array([[100.0]], dtype=float)
    params = ENNParams(
        k_num_neighbors=1, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post_incl = model.conditional_posterior(
        x_whatif,
        y_whatif,
        x_test,
        params=params,
        flags=PosteriorFlags(exclude_nearest=False),
        yvar_whatif=0.1 * np.ones_like(y_whatif),
    )
    post_excl = model.conditional_posterior(
        x_whatif,
        y_whatif,
        x_test,
        params=params,
        flags=PosteriorFlags(exclude_nearest=True),
        yvar_whatif=0.1 * np.ones_like(y_whatif),
    )
    assert np.allclose(post_incl.mu, 100.0)
    assert not np.allclose(post_excl.mu, 100.0)


def test_conditional_posterior_matches_augmented_model_exactly():
    rng = np.random.default_rng(0)
    n_train, n_whatif, d = 8, 3, 3
    train_x = rng.standard_normal((n_train, d))
    train_y = train_x.sum(axis=1, keepdims=True).astype(float)
    x_whatif = rng.standard_normal((n_whatif, d))
    y_whatif = x_whatif.sum(axis=1, keepdims=True).astype(float)
    x_test = rng.standard_normal((5, d))
    params = ENNParams(
        k_num_neighbors=4, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    flags = PosteriorFlags(exclude_nearest=True)
    enn_a = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar=None, work_dir=fresh_work_dir()
    )
    post_a = enn_a.conditional_posterior(
        x_whatif, y_whatif, x_test, params=params, flags=flags
    )
    enn_b = EpistemicNearestNeighbors(
        np.concatenate([train_x, x_whatif], axis=0),
        np.concatenate([train_y, y_whatif], axis=0),
        train_yvar=None,
        work_dir=fresh_work_dir(),
    )
    post_b = enn_b.posterior(x_test, params=params, flags=flags)
    assert np.allclose(post_a.mu, post_b.mu)
    assert np.allclose(post_a.se, post_b.se)


def test_conditional_posterior_requires_yvar_whatif_when_model_has_yvar():
    x = np.array([[0.0], [1.0], [2.0]])
    y = np.array([[0.0], [10.0], [0.0]])
    model = EpistemicNearestNeighbors(
        x, y, train_yvar=np.full((3, 1), 100.0), work_dir=fresh_work_dir()
    )
    params = ENNParams(
        k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.01
    )
    xw, yw, q = np.array([[1.0]]), np.array([[0.0]]), np.array([[0.9]])
    with pytest.raises(ValueError, match="yvar_whatif is required"):
        model.conditional_posterior(xw, yw, q, params=params)
    cond = model.conditional_posterior(
        xw, yw, q, params=params, yvar_whatif=np.array([[100.0]])
    )
    added = EpistemicNearestNeighbors(
        np.vstack([x, xw]),
        np.vstack([y, yw]),
        train_yvar=np.full((4, 1), 100.0),
        work_dir=fresh_work_dir(),
    ).posterior(q, params=params)
    np.testing.assert_allclose(cond.mu, added.mu, rtol=1e-12)
    np.testing.assert_allclose(cond.se, added.se, rtol=1e-12)


def test_exclude_nearest_rows_are_independent_of_the_batch():
    x = np.array([[0.0], [1.0]])
    model = EpistemicNearestNeighbors(x, np.array([[1.0], [30.0]]), work_dir=fresh_work_dir())
    params = ENNParams(
        k_num_neighbors=10, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    excl = PosteriorFlags(exclude_nearest=True)
    xw, yw = np.array([[2.0]]), np.array([[5.0]])

    def cond(q):
        return model.conditional_posterior(xw, yw, q, params=params, flags=excl).mu[:, 0]

    alone = [cond(np.array([[v]]))[0] for v in (0.0, 0.5)]
    np.testing.assert_array_equal(cond(np.array([[0.0], [0.5]])), alone)
    np.testing.assert_array_equal(cond(np.array([[0.5], [0.0]])), alone[::-1])
    draws, idx = model.conditional_posterior_function_draw(
        xw, yw, np.array([[0.0], [0.5]]), params=params, function_seeds=[1, 2], flags=excl
    )
    assert draws.shape[:2] == (2, 1)
    np.testing.assert_array_equal(idx, [[1, 2, -1], [0, 1, 2]])
