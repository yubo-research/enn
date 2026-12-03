"""Tests for bound-aware ENNNormal.sample and confidence_interval."""

from __future__ import annotations

import numpy as np
import pytest

from enn import EpistemicNearestNeighbors
from enn.enn.enn_normal import ENNNormal
from enn.enn.enn_params import ENNParams
from evals.harness.work_dirs import fresh_work_dir
from ops.qa import (
    frac_at_bound,
    frac_outside_interval,
    make_bounded_1d_xy,
    y_bounds_array,
)

CASES = [
    (0.0, np.inf),
    (0.0, 1.0),
    (-np.inf, 0.0),
    (-1.0, 1.0),
    (-3.0, 7.0),
    (-np.inf, 4.0),
    (2.0, np.inf),
]


def _assert_in_interval(values: np.ndarray, lo: float, hi: float) -> None:
    assert frac_outside_interval(values, lo, hi) == 0.0


@pytest.mark.parametrize("lo,hi", CASES)
def test_confidence_interval_stays_in_closed_interval(lo, hi):
    rng = np.random.default_rng(7)
    x_train, y_train = make_bounded_1d_xy(24, rng, lo, hi, y_scale=1.5, y_center=0.0)
    x_test = np.linspace(0.0, 1.0, 40).reshape(-1, 1)
    model = EpistemicNearestNeighbors(
        x_train,
        y_train,
        y_bounds=y_bounds_array(lo, hi),
        work_dir=fresh_work_dir(),
    )
    params = ENNParams(
        k_num_neighbors=3,
        epistemic_variance_scale=1.0,
        aleatoric_variance_scale=0.1,
    )
    post = model.posterior(x_test, params=params)
    lower, upper = post.confidence_interval(0.95)
    _assert_in_interval(lower, lo, hi)
    _assert_in_interval(upper, lo, hi)
    median = np.clip(post.mu, lo, hi)
    assert np.all(lower <= median)
    assert np.all(upper >= median)


def test_interval_levels_are_nested_and_mass_on_the_bound_shows_as_an_endpoint():
    lo, hi = 0.0, np.inf
    rng = np.random.default_rng(3)
    x_train, y_train = make_bounded_1d_xy(40, rng, lo, hi, y_scale=1.0, y_center=0.0)
    assert frac_at_bound(y_train, lo, hi) > 0.2, "the fixture must have mass at 0"
    model = EpistemicNearestNeighbors(
        x_train, y_train, y_bounds=y_bounds_array(lo, hi), work_dir=fresh_work_dir()
    )
    params = ENNParams(
        k_num_neighbors=4, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    post = model.posterior(np.linspace(0.0, 1.0, 50).reshape(-1, 1), params=params)
    lo50, hi50 = post.confidence_interval(0.5)
    lo90, hi90 = post.confidence_interval(0.9)
    lo99, hi99 = post.confidence_interval(0.99)
    assert np.all(lo99 <= lo90) and np.all(lo90 <= lo50)
    assert np.all(hi50 <= hi90) and np.all(hi90 <= hi99)
    assert np.any(lo90 == 0.0), "where the latent sits below 0 the lower endpoint is 0"
    assert np.all(np.isfinite(hi99))


def test_confidence_interval_unbounded_matches_linear():
    mu = np.array([[1.0, -2.0]], dtype=float)
    se = np.array([[0.2, 0.5]], dtype=float)
    post = ENNNormal(mu=mu, se=se, se_epi=se.copy(), se_ale=np.zeros_like(se))
    lower, upper = post.confidence_interval(0.95)
    from enn._rust import z_crit

    z_impl = z_crit(0.95)
    assert z_impl == pytest.approx(1.959963984540054, abs=1e-12)
    np.testing.assert_allclose(lower, mu - z_impl * se)
    np.testing.assert_allclose(upper, mu + z_impl * se)


def test_sample_and_function_draw_respect_y_bounds():
    lo, hi = -3.0, 7.0
    rng = np.random.default_rng(11)
    x_train, y_train = make_bounded_1d_xy(16, rng, lo, hi, y_scale=6.0, y_center=2.0)
    x_test = np.linspace(0.0, 1.0, 80).reshape(-1, 1)
    model = EpistemicNearestNeighbors(
        x_train,
        y_train,
        y_bounds=y_bounds_array(lo, hi),
        work_dir=fresh_work_dir(),
    )
    params = ENNParams(
        k_num_neighbors=4,
        epistemic_variance_scale=1.0,
        aleatoric_variance_scale=0.05,
    )
    post = model.posterior(x_test, params=params)
    samples = post.sample(128, seed=0)
    _assert_in_interval(samples, lo, hi)
    assert frac_at_bound(samples, lo, hi) > 0.0

    draws, _ = model.posterior_function_draw(
        x_test, params=params, function_seeds=list(range(32))
    )
    _assert_in_interval(draws, lo, hi)


def test_sample_mass_on_the_bound_matches_the_latent_tail():
    mu = np.array([[0.0]], dtype=float)
    se = np.array([[1.0]], dtype=float)
    post = ENNNormal(
        mu=mu,
        se=se,
        se_epi=se.copy(),
        se_ale=np.zeros_like(se),
        y_bounds=y_bounds_array(0.0, np.inf),
    )
    draws = post.sample(20_000, seed=5)
    assert np.all(draws >= 0.0)
    assert np.mean(draws == 0.0) == pytest.approx(0.5, abs=0.02)


INVALID_BOUNDS = [
    [[1.0, 0.0]],
    [[np.nan, 1.0]],
    [[0.5, 0.5]],
    [[np.inf, np.inf]],
]


@pytest.mark.parametrize("bounds", INVALID_BOUNDS)
def test_invalid_y_bounds_raise_value_error_not_a_rust_panic(bounds):
    from enn import _rust

    mu = np.array([[0.5]], dtype=float)
    se = np.array([[0.3]], dtype=float)
    b = np.array(bounds, dtype=float)
    with pytest.raises(ValueError):
        ENNNormal(mu, se, se.copy(), np.zeros_like(se), y_bounds=b)
    with pytest.raises(ValueError):
        _rust.sample_normal(mu, se, 4, 0, b)
    with pytest.raises(ValueError):
        _rust.confidence_interval(mu, se, 0.9, b)
