"""Tests for optional per-metric y bounds (censored Gaussian on the natural scale)."""

from __future__ import annotations

import numpy as np
import pytest

from enn import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams
from enn.turbo.config import ENNFitConfig, ENNSurrogateConfig, turbo_enn_config
from enn.turbo.rust_optimizer import create_optimizer
from evals.harness.work_dirs import fresh_work_dir

UNIT = np.array([[0.0, 1.0]], dtype=float)
PARAMS = ENNParams(
    k_num_neighbors=2, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
)


def test_observations_on_the_bounds_are_accepted_and_stored_as_given():
    train_x = np.array([[0.0], [1.0], [0.5]], dtype=float)
    train_y = np.array([[0.0], [1.0], [0.4]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, y_bounds=UNIT, work_dir=fresh_work_dir()
    )
    np.testing.assert_array_equal(model._train_y, train_y)
    _, stored, _ = model.train_rows_at([0, 1, 2])
    np.testing.assert_array_equal(stored, train_y)
    assert float(model._y_scale.ravel()[0]) == pytest.approx(train_y.std())


def test_y_outside_the_closed_interval_is_rejected():
    with pytest.raises(ValueError, match="outside y_bounds"):
        EpistemicNearestNeighbors(
            np.array([[0.0]], dtype=float),
            np.array([[-1e-9]], dtype=float),
            y_bounds=UNIT,
            work_dir=fresh_work_dir(),
        )
    model = EpistemicNearestNeighbors(
        np.array([[0.0]], dtype=float),
        np.array([[0.5]], dtype=float),
        y_bounds=np.array([[0.0, np.inf]]),
        work_dir=fresh_work_dir(),
    )
    model.add(np.array([[0.5]]), np.array([[0.0]]))
    with pytest.raises(ValueError, match="outside y_bounds"):
        model.add(np.array([[1.0]]), np.array([[-0.5]]))


def test_shape_strict_no_broadcast():
    with pytest.raises(ValueError, match=r"expected \[2, 2\]"):
        EpistemicNearestNeighbors(
            np.array([[0.0], [1.0]], dtype=float),
            np.array([[0.1, 0.2], [0.3, 0.4]], dtype=float),
            y_bounds=UNIT,
            work_dir=fresh_work_dir(),
        )


def test_posterior_intervals_and_samples_are_clipped_but_mu_is_the_latent_mean():
    train_x = np.array([[0.0], [0.1], [0.2], [1.0]], dtype=float)
    train_y = np.array([[0.0], [0.0], [0.0], [1.0]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, y_bounds=UNIT, work_dir=fresh_work_dir()
    )
    post = model.posterior(np.array([[0.05], [0.9]]), params=PARAMS)
    np.testing.assert_array_equal(post.y_bounds, UNIT)
    lower, upper = post.confidence_interval(0.95)
    assert lower[0, 0] == 0.0, "three zero neighbours put mass on the lower bound"
    assert np.all((lower >= 0.0) & (upper <= 1.0))
    assert np.all(lower <= np.clip(post.mu, 0.0, 1.0))
    assert np.all(upper >= np.clip(post.mu, 0.0, 1.0))
    draws = post.sample(64, seed=0)
    assert draws.shape == (*post.mu.shape, 64)
    assert np.all((draws >= 0.0) & (draws <= 1.0))
    assert np.any(draws[0] == 0.0), "samples must reproduce the mass on the bound"
    fn_draws, _ = model.posterior_function_draw(
        np.array([[0.05]]), params=PARAMS, function_seeds=list(range(16))
    )
    assert np.all((fn_draws >= 0.0) & (fn_draws <= 1.0))


def test_unbounded_default_matches_identity():
    train_x = np.array([[0.0], [1.0]], dtype=float)
    train_y = np.array([[1.0], [2.0]], dtype=float)
    model = EpistemicNearestNeighbors(train_x, train_y, work_dir=fresh_work_dir())
    post = model.posterior(train_x, params=PARAMS)
    assert post.y_bounds is None
    draws = post.sample(8, seed=1)
    assert np.isfinite(draws).all()


def test_optimizer_accepts_tells_on_the_bounds():
    cfg = turbo_enn_config(
        enn=ENNSurrogateConfig(k=2, fit=ENNFitConfig(num_fit_samples=5), y_bounds=UNIT),
        num_init=2,
    )
    opt = create_optimizer(
        bounds=np.array([[0.0, 1.0]], dtype=float),
        config=cfg,
        seed=7,
        work_dir=fresh_work_dir(),
    )
    x = opt.ask(2)
    y = np.array([[0.0], [1.0]], dtype=float)
    opt.tell(x, y)
    np.testing.assert_array_equal(opt.y_obs.view(), y)
    x2 = opt.ask(1)
    assert x2.shape == (1, 1)


def test_disk_reopen_loads_y_bounds(tmp_path):
    work = tmp_path / "enn_yb"
    train_x = np.array([[0.0], [1.0]], dtype=float)
    train_y = np.array([[0.0], [0.8]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, y_bounds=UNIT, work_dir=str(work)
    )
    model.persist_index_to_disk()
    del model

    reopened = EpistemicNearestNeighbors.open(work)
    np.testing.assert_allclose(reopened._train_y, train_y)
    np.testing.assert_array_equal(reopened.rust_backend.y_bounds, UNIT)


def test_multi_metric_bounds():
    bounds = np.array([[0.0, 1.0], [0.0, np.inf]], dtype=float)
    train_x = np.array([[0.0], [1.0]], dtype=float)
    train_y = np.array([[0.0, 1.5], [1.0, 0.0]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, y_bounds=bounds, work_dir=fresh_work_dir()
    )
    np.testing.assert_allclose(model._train_y, train_y)
    post = model.posterior(train_x, params=PARAMS)
    assert post.mu.shape[-1] == 2
    lower, upper = post.confidence_interval(0.8)
    assert np.all(lower[..., 0] >= 0.0) and np.all(upper[..., 0] <= 1.0)
    assert np.all(lower[..., 1] >= 0.0) and np.all(np.isfinite(upper[..., 1]))


def test_all_zero_metric_fits_and_predicts_finitely():
    from enn.enn.enn_fitter import ENNStatefulFitter

    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=(20, 1))
    y = np.zeros((20, 1), dtype=float)
    model = EpistemicNearestNeighbors(
        x, y, y_bounds=np.array([[0.0, np.inf]]), work_dir=fresh_work_dir()
    )
    params = ENNStatefulFitter(k=5, seed=0).ask(
        model, num_fit_candidates=10, num_fit_samples=10
    )
    post = model.posterior(np.array([[0.25], [0.75]]), params=params)
    lo, hi = post.confidence_interval(0.9)
    draws = post.sample(64, seed=1)
    assert np.all(lo == 0.0) and np.all(np.isfinite(hi)) and np.all(hi >= 0.0)
    assert np.all(np.isfinite(draws)) and np.all(draws >= 0.0)

