from __future__ import annotations

import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams, PosteriorFlags
from evals.harness.work_dirs import fresh_work_dir


def test_posterior_function_sample_basic():
    rng = np.random.default_rng(42)
    train_x = rng.standard_normal((20, 3))
    train_y = train_x.sum(axis=1, keepdims=True)
    model = EpistemicNearestNeighbors(
        train_x, train_y, 0.1 * np.ones_like(train_y), work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((5, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    draws, idx = model.posterior_function_draw(
        x_test, params=params, function_seeds=[123]
    )
    sample = draws[:, :, 0]
    assert sample.shape == (5, 1) and np.all(np.isfinite(sample))
    assert idx.shape == (5, 5)


def test_posterior_function_sample_deterministic():
    rng = np.random.default_rng(42)
    train_x = rng.standard_normal((20, 3))
    model = EpistemicNearestNeighbors(
        train_x, train_x.sum(axis=1, keepdims=True), work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((5, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    sample1 = model.posterior_function_draw(x_test, params=params, function_seeds=[42])[
        0
    ][:, :, 0]
    assert np.allclose(
        sample1,
        model.posterior_function_draw(x_test, params=params, function_seeds=[42])[0][
            :, :, 0
        ],
    )
    assert not np.allclose(
        sample1,
        model.posterior_function_draw(x_test, params=params, function_seeds=[43])[0][
            :, :, 0
        ],
    )


def test_posterior_function_sample_batch_basic():
    rng = np.random.default_rng(42)
    train_x = rng.standard_normal((20, 3))
    train_y = train_x.sum(axis=1, keepdims=True)
    model = EpistemicNearestNeighbors(
        train_x, train_y, 0.1 * np.ones_like(train_y), work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((5, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    samples, idx = model.posterior_function_draw(
        x_test, params=params, function_seeds=[10, 20, 30]
    )
    assert samples.shape == (5, 1, 3) and np.all(np.isfinite(samples))
    assert idx.shape == (5, 5)


def test_posterior_function_sample_batch_matches_single_seed():
    rng = np.random.default_rng(42)
    train_x = rng.standard_normal((20, 3))
    model = EpistemicNearestNeighbors(
        train_x, train_x.sum(axis=1, keepdims=True), work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((5, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    batch, _ = model.posterior_function_draw(
        x_test, params=params, function_seeds=[100, 200, 300]
    )
    for i, seed in enumerate([100, 200, 300]):
        assert np.allclose(
            batch[:, :, i],
            model.posterior_function_draw(x_test, params=params, function_seeds=[seed])[
                0
            ][:, :, 0],
        )


def test_posterior_function_sample_batch_with_multiple_metrics():
    rng = np.random.default_rng(42)
    train_x = rng.standard_normal((20, 3))
    model = EpistemicNearestNeighbors(
        train_x, rng.standard_normal((20, 2)), work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((5, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    samples, _ = model.posterior_function_draw(
        x_test, params=params, function_seeds=[1, 2, 3, 4]
    )
    assert samples.shape == (5, 2, 4) and np.all(np.isfinite(samples))


def test_posterior_function_sample_batch_empty_k():
    rng = np.random.default_rng(42)
    train_x = rng.standard_normal((2, 3))
    train_y = train_x.sum(axis=1, keepdims=True)
    model = EpistemicNearestNeighbors(train_x, train_y, work_dir=fresh_work_dir())
    x_test = rng.standard_normal((5, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    samples, idx = model.posterior_function_draw(
        x_test,
        params=params,
        function_seeds=[1, 2],
        flags=PosteriorFlags(exclude_nearest=True),
    )

    assert samples.shape == (5, 1, 2)
    assert idx.shape == (5, 2)


def test_posterior_function_draws_are_noise_free_function_draws():
    """Function draws sample the latent function: marginal std is se_epi, not total se."""
    rng = np.random.default_rng(0)
    train_x = rng.standard_normal((40, 2))
    train_y = train_x.sum(axis=1, keepdims=True)
    train_yvar = 0.25 * np.ones_like(train_y)
    model = EpistemicNearestNeighbors(
        train_x, train_y, train_yvar, work_dir=fresh_work_dir()
    )
    x_test = rng.standard_normal((6, 2))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    post = model.posterior(x_test, params=params)
    assert np.all(post.se_ale > 0.0)
    draws = model.posterior_function_draw(
        x_test, params=params, function_seeds=list(range(1500))
    )[0][:, 0, :]
    np.testing.assert_allclose(draws.std(axis=1, ddof=1), post.se_epi[:, 0], rtol=0.08)
