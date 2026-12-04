from __future__ import annotations

import numpy as np
import pytest
from enn_helpers import enn_all_train_rows

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams, PosteriorFlags
from evals.harness.work_dirs import fresh_work_dir


def _params(
    k: int,
    *,
    epistemic_variance_scale: float = 1.0,
    aleatoric_variance_scale: float = 0.0,
):
    return ENNParams(
        k_num_neighbors=int(k),
        epistemic_variance_scale=float(epistemic_variance_scale),
        aleatoric_variance_scale=float(aleatoric_variance_scale),
    )


def test_ennnormal_sample_shape_and_clip():
    import conftest

    model, _x, _y, _yvar, rng = conftest.make_enn_model()
    params = ENNParams(
        k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    normal = model.posterior(rng.standard_normal((2, 3)), params=params)
    samples = normal.sample(5, seed=0, clip=1.0)
    assert samples.shape == (2, 1, 5)
    half = normal.se[..., None]
    assert np.all(np.abs(samples - normal.mu[..., None]) <= half + 1e-12)


def test_epistemic_nearest_neighbors_posterior_and_var_scale():
    import conftest

    model, _train_x, _train_y, _train_yvar, rng = conftest.make_enn_model()
    x_test = rng.standard_normal((4, 3))
    params = ENNParams(
        k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post = model.posterior(x_test, params=params)
    assert post.mu.shape == (4, 1)
    assert post.se.shape == (4, 1)
    post_changed = model.posterior(
        x_test,
        params=ENNParams(
            k_num_neighbors=5,
            epistemic_variance_scale=0.5,
            aleatoric_variance_scale=0.0,
        ),
        flags=PosteriorFlags(exclude_nearest=True),
    )
    assert post_changed.mu.shape == (4, 1)
    assert post_changed.se.shape == (4, 1)


def test_epistemic_nearest_neighbors_with_no_observations_returns_prior_like_posterior():
    rng = np.random.default_rng(0)
    d = 3
    x = np.zeros((0, d), dtype=float)
    y = np.zeros((0, 1), dtype=float)
    yvar = np.ones_like(y, dtype=float)
    model = EpistemicNearestNeighbors(x, y, yvar, work_dir=fresh_work_dir())
    x_test = rng.standard_normal((5, d))
    post = model.posterior(
        x_test,
        params=ENNParams(
            k_num_neighbors=3,
            epistemic_variance_scale=1.0,
            aleatoric_variance_scale=0.0,
        ),
    )
    assert post.mu.shape == (5, 1)
    assert post.se.shape == (5, 1)
    assert np.allclose(post.mu, 0.0)
    # With no observations the posterior is the prior: sd = 1 / sqrt(MIN_PRIOR_PRECISION = 0.01).
    assert np.allclose(post.se, 10.0)


@pytest.mark.parametrize("num_obs", [1, 2, 3])
def test_epistemic_nearest_neighbors_with_few_observations_has_valid_posterior(
    num_obs: int,
):
    rng = np.random.default_rng(0)
    d = 3
    x = rng.standard_normal((num_obs, d))
    y = (x.sum(axis=1, keepdims=True)).astype(float)
    yvar = 0.1 * np.ones_like(y)
    model = EpistemicNearestNeighbors(x, y, yvar, work_dir=fresh_work_dir())
    x_test = rng.standard_normal((5, d))
    post = model.posterior(x_test, params=_params(3))
    assert post.mu.shape == (5, 1)
    assert post.se.shape == (5, 1)
    assert np.all(np.isfinite(post.mu))
    assert np.all(np.isfinite(post.se))


@pytest.mark.parametrize(
    "flags,k_vals",
    [
        (PosteriorFlags(), [3, 5, 7]),
        (PosteriorFlags(exclude_nearest=True), [3, 5]),
    ],
)
def test_batch_posterior_matches_individual_posterior_calls(flags, k_vals):
    import conftest

    model, _train_x, _train_y, _train_yvar, rng = conftest.make_enn_model()
    x_test = rng.standard_normal((4, 3))
    paramss = [
        ENNParams(
            k_num_neighbors=k,
            epistemic_variance_scale=1.0 / (i + 1),
            aleatoric_variance_scale=0.0,
        )
        for i, k in enumerate(k_vals)
    ]
    post_batch = model.batch_posterior(x_test, paramss=paramss, flags=flags)
    assert post_batch.mu.shape == (len(paramss), x_test.shape[0], model.num_outputs)
    assert post_batch.se.shape == (len(paramss), x_test.shape[0], model.num_outputs)
    for i, params in enumerate(paramss):
        post = model.posterior(x_test, params=params, flags=flags)
        assert np.allclose(post_batch.mu[i], post.mu) and np.allclose(
            post_batch.se[i], post.se
        )


def test_epistemic_nearest_neighbors_with_sobol_indices():
    rng = np.random.default_rng(0)
    n = 50
    d = 3
    x = rng.standard_normal((n, d))
    y = (x[:, 0] + 0.1 * x[:, 1] + 0.01 * rng.standard_normal(n)).reshape(-1, 1)
    yvar = 0.1 * np.ones_like(y)
    model = EpistemicNearestNeighbors(x, y, yvar, work_dir=fresh_work_dir())
    x_test = rng.standard_normal((4, d))
    params = ENNParams(
        k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post = model.posterior(x_test, params=params)
    assert post.mu.shape == (4, 1) and post.se.shape == (4, 1)
    assert np.all(np.isfinite(post.mu)) and np.all(np.isfinite(post.se))


def test_epistemic_nearest_neighbors_multiple_metrics():
    rng = np.random.default_rng(0)
    n = 20
    d = 3
    x = rng.standard_normal((n, d))
    y = rng.standard_normal((n, 2))
    yvar = 0.1 * np.ones_like(y)
    model = EpistemicNearestNeighbors(x, y, yvar, work_dir=fresh_work_dir())
    x_test = rng.standard_normal((4, d))
    params = ENNParams(
        k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post = model.posterior(x_test, params=params)
    assert post.mu.shape == (4, 2) and post.se.shape == (4, 2)


def test_batch_posterior_exclude_nearest_with_k_larger_than_available():
    rng = np.random.default_rng(0)
    n = 5
    d = 3
    train_x = rng.standard_normal((n, d))
    train_y = (train_x.sum(axis=1, keepdims=True)).astype(float)
    train_yvar = 0.1 * np.ones_like(train_y)
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar, work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((4, d))
    params = ENNParams(
        k_num_neighbors=10, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post = model.batch_posterior(
        x_test, paramss=[params], flags=PosteriorFlags(exclude_nearest=True)
    )
    assert post.mu.shape == (1, 4, 1) and post.se.shape == (1, 4, 1)
    assert np.all(np.isfinite(post.mu))
    assert np.all(np.isfinite(post.se))


def test_batch_posterior_exclude_nearest_mixed_self_novel_k_equals_n():
    """Mixed LOO/novel batch must not cast padded -1 neighbor ids into row_y."""
    rng = np.random.default_rng(0)
    n = d = k = 10
    train_x = rng.standard_normal((n, d)) * 10.0
    train_y = rng.standard_normal((n, 1))
    train_yvar = 0.01 * np.ones_like(train_y)
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar, weighting=True, work_dir=fresh_work_dir()
    )
    x_query = np.vstack([train_x[:5], rng.standard_normal((5, d)) * 10.0])
    params = ENNParams(
        k_num_neighbors=k, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post = model.batch_posterior(
        x_query,
        paramss=[params],
        flags=PosteriorFlags(exclude_nearest=True),
    )
    assert post.mu.shape == (1, 10, 1)
    assert np.all(np.isfinite(post.mu))
    assert np.all(np.isfinite(post.se))


def test_epistemic_nearest_neighbors_with_yvar_none():
    rng = np.random.default_rng(42)
    n = 20
    d = 3
    train_x = rng.standard_normal((n, d))
    train_y = train_x.sum(axis=1, keepdims=True) + rng.standard_normal((n, 1)) * 0.1
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar=None, work_dir=fresh_work_dir()
    )
    assert len(model) == n
    _, _, yvar = enn_all_train_rows(model)
    assert yvar is None
    x_test = rng.standard_normal((10, d))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post = model.posterior(x_test, params=params)
    assert post.mu.shape == (10, 1)
    assert post.se.shape == (10, 1)
    assert np.all(np.isfinite(post.mu))
    assert np.all(np.isfinite(post.se))


def test_epistemic_nearest_neighbors_constant_y_scale_is_safe():
    rng = np.random.default_rng(0)
    n = 20
    d = 3
    train_x = rng.standard_normal((n, d))
    train_y = np.zeros((n, 1), dtype=float)
    train_yvar = 0.1 * np.ones_like(train_y)
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar, work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((5, d))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    post = model.posterior(x_test, params=params)
    assert np.all(np.isfinite(post.mu))
    assert np.all(np.isfinite(post.se))


def test_epistemic_nearest_neighbors_init_validates_inputs():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        EpistemicNearestNeighbors(
            rng.random(10), np.zeros((10, 1)), work_dir=fresh_work_dir()
        )
    with pytest.raises(ValueError):
        EpistemicNearestNeighbors(
            rng.random((10, 3)), rng.random(10), work_dir=fresh_work_dir()
        )
    with pytest.raises(ValueError):
        EpistemicNearestNeighbors(
            rng.random((10, 3)), rng.random((5, 1)), work_dir=fresh_work_dir()
        )
    with pytest.raises(ValueError):
        EpistemicNearestNeighbors(
            rng.random((10, 3)),
            rng.random((10, 1)),
            rng.random(10),
            work_dir=fresh_work_dir(),
        )
    with pytest.raises(ValueError):
        EpistemicNearestNeighbors(
            rng.random((10, 3)),
            rng.random((10, 1)),
            rng.random((10, 2)),
            work_dir=fresh_work_dir(),
        )


def test_epistemic_nearest_neighbors_init_explicit():
    rng = np.random.default_rng(42)
    n, d = 20, 3
    train_x = rng.standard_normal((n, d))
    train_y = train_x.sum(axis=1, keepdims=True)
    train_yvar = 0.1 * np.ones_like(train_y)
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar, work_dir=fresh_work_dir()
    )
    assert len(model) == n
    assert model.num_outputs == 1
    x_at, y_at, yvar_at = enn_all_train_rows(model)
    assert x_at is not None
    assert y_at is not None
    assert yvar_at is not None


def test_add_updates_y_scale_for_posterior_se():
    """Test that add() updates _y_scale so posterior se values remain correct.

    Bug: When add() is called with data that has different variance than the
    initial data, the _y_scale is not recalculated. This causes posterior
    standard error estimates to be dramatically wrong - potentially orders
    of magnitude off.
    """
    rng = np.random.default_rng(42)
    d = 3

    x_init = rng.random((5, d))
    y_init = rng.random((5, 1)) * 0.1

    model_incremental = EpistemicNearestNeighbors(
        x_init, y_init, work_dir=fresh_work_dir()
    )

    x_new = rng.random((3, d))
    y_new = rng.random((3, 1)) * 100
    model_incremental.add(x_new, y_new)

    all_x = np.vstack([x_init, x_new])
    all_y = np.vstack([y_init, y_new])
    model_fresh = EpistemicNearestNeighbors(all_x, all_y, work_dir=fresh_work_dir())

    params = ENNParams(
        k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    x_test = rng.random((2, d))

    post_incremental = model_incremental.posterior(x_test, params=params)
    post_fresh = model_fresh.posterior(x_test, params=params)

    np.testing.assert_allclose(post_incremental.mu, post_fresh.mu, rtol=1e-6)

    np.testing.assert_allclose(post_incremental.se, post_fresh.se, rtol=0.01)


def test_incremental_add_weighting_matches_fresh_model():
    """Regression: incremental add() with weighting must match fresh construction."""
    rng = np.random.default_rng(42)
    d = 3
    x_init = rng.standard_normal((10, d))
    y_init = rng.standard_normal((10, 1))
    x_new = rng.standard_normal((5, d))
    y_new = rng.standard_normal((5, 1))

    model_incremental = EpistemicNearestNeighbors(
        x_init, y_init, weighting=True, work_dir=fresh_work_dir()
    )
    model_incremental.add(x_new, y_new)

    all_x = np.vstack([x_init, x_new])
    all_y = np.vstack([y_init, y_new])
    model_fresh = EpistemicNearestNeighbors(
        all_x, all_y, weighting=True, work_dir=fresh_work_dir()
    )

    params = ENNParams(
        k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    x_test = rng.standard_normal((4, d))
    post_incremental = model_incremental.posterior(x_test, params=params)
    post_fresh = model_fresh.posterior(x_test, params=params)
    np.testing.assert_allclose(post_incremental.mu, post_fresh.mu, rtol=1e-6)
    np.testing.assert_allclose(post_incremental.se, post_fresh.se, rtol=0.01)
