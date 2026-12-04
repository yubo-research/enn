"""Contract tests for the posterior result types ENNDistribution and ENNNormal."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from enn import (
    Bernoulli,
    Censored,
    ENNDistribution,
    ENNNormal,
    EpistemicNearestNeighbors,
    Poisson,
    Uncertainty,
)
from enn.enn.enn_params import ENNParams, PosteriorFlags
from evals.harness.work_dirs import fresh_work_dir

PARAMS = ENNParams(
    k_num_neighbors=3, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
)
QUERY = np.array([[0.2], [0.7]], dtype=float)


def _model(y, families=None):
    x = np.linspace(0.0, 1.0, len(y)).reshape(-1, 1)
    return EpistemicNearestNeighbors(
        x, np.asarray(y, dtype=float).reshape(len(y), -1), work_dir=fresh_work_dir(), families=families
    )


def _gaussian():
    return _model(np.sin(np.linspace(0, 3, 12))).posterior(QUERY, params=PARAMS)


def _counts():
    y = np.c_[np.arange(12) % 4, (np.arange(12) > 5).astype(float)]
    return _model(y, [Poisson(), Bernoulli()]).posterior(QUERY, params=PARAMS)


def test_classes_exist_and_normal_is_a_distribution():
    assert inspect.isclass(ENNDistribution) and inspect.isclass(ENNNormal)
    assert issubclass(ENNNormal, ENNDistribution)


def test_posterior_returns_normal_only_for_closed_form_families():
    assert isinstance(_gaussian(), ENNNormal)
    censored = _model(np.clip(np.linspace(-1, 2, 12), 0, 1), Censored(0.0, 1.0))
    assert isinstance(censored.posterior(QUERY, params=PARAMS), ENNNormal)
    counts = _counts()
    assert isinstance(counts, ENNDistribution) and not isinstance(counts, ENNNormal)
    assert counts.families == (Poisson(), Bernoulli())


def test_normal_accessors_are_latent_se_shortcuts():
    out = _gaussian()
    for name in ("mu", "se", "se_epi", "se_ale", "idx"):
        assert hasattr(out, name)
    np.testing.assert_array_equal(out.mu, out.latent_mean())
    np.testing.assert_allclose(out.se, np.hypot(out.se_epi, out.se_ale), rtol=1e-12)
    for level in (0.1, 0.3, 0.5, 0.9, 0.99):
        from enn._rust import z_crit

        for kind, se in (("epistemic", out.se_epi), ("aleatoric", out.se_ale), ("total", out.se)):
            lo, hi = out.latent_confidence_bounds(level, kind)
            np.testing.assert_allclose((hi - lo) / (2 * z_crit(level)), se, rtol=1e-12)
    assert out.idx.shape == (2, 3)


def test_method_signatures_take_level_kind_and_seed():
    assert list(inspect.signature(ENNDistribution.confidence_bounds).parameters) == [
        "self",
        "level",
        "kind",
    ]
    assert list(inspect.signature(ENNDistribution.sample).parameters) == [
        "self",
        "num_samples",
        "seed",
        "kind",
        "clip",
    ]
    assert not hasattr(ENNDistribution, "confidence_interval")


def test_every_method_works_for_count_families():
    out = _counts()
    assert out.mean().shape == (2, 2)
    for kind in ("epistemic", "aleatoric", Uncertainty.TOTAL):
        lo, hi = out.confidence_bounds(0.9, kind)
        assert np.all(lo <= hi)
        assert out.sample(5, seed=1, kind=kind).shape == (2, 2, 5)
    np.testing.assert_array_equal(out.latent_se("aleatoric"), 0.0)
    lp = out.log_prob(np.array([[1.0, 0.0], [2.0, 1.0]]))
    assert lp.shape == (2, 2) and np.all(lp < 0.0)
    with pytest.raises(ValueError):
        out.log_prob(np.array([[1.5, 0.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        out.confidence_bounds(0.9, "both")


def test_posterior_flags_have_no_observation_noise():
    assert not hasattr(PosteriorFlags(), "observation_noise")


def test_default_uncertainty_kind_is_the_same_for_every_method():
    out = _gaussian()
    total = out.latent_se(Uncertainty.TOTAL)
    np.testing.assert_array_equal(out.latent_se(), total)
    lo, hi = out.latent_confidence_bounds(0.95)
    lo_t, hi_t = out.latent_confidence_bounds(0.95, "total")
    np.testing.assert_array_equal(lo, lo_t)
    np.testing.assert_array_equal(hi, hi_t)
    np.testing.assert_array_equal(out.sample(8, 0), out.sample(8, 0, "total"))
    assert not np.allclose(out.latent_se(), out.latent_se("epistemic"))
