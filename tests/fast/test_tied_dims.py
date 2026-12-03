from __future__ import annotations

import numpy as np
import pytest

from enn.enn import metric_stream as ms
from enn.enn.cat_codes import CatEncoder, DimKind
from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.turbo.config.enn_x_scaling import (
    validate_tied_dims,
)
from evals.harness.work_dirs import fresh_work_dir


def _mixed(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Columns: 0 continuous (wide, relevant), 1 continuous noise, 2-4 one-hot category (relevant)."""
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, 3, n)
    x = np.column_stack([10 * rng.random(n), rng.random(n), np.eye(3)[cat]])
    y = (
        np.sin(0.4 * x[:, 0])
        + np.array([0.0, 1.0, -1.0])[cat]
        + 0.05 * rng.standard_normal(n)
    )
    return x, y


def _encoded_mixed(n: int, seed: int = 0):
    """Continuous signal, continuous noise, one-hot category, Rademacher category."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 3, n)
    wide = rng.integers(0, 20, n)
    raw = np.column_stack([10 * rng.random(n), rng.random(n), small, wide])
    encoder = CatEncoder(
        (
            DimKind.CONTINUOUS,
            DimKind.CONTINUOUS,
            DimKind.CATEGORICAL,
            DimKind.CATEGORICAL,
        ),
        (None, None, 3, 20),
        seed=1,
    )
    signal = np.array([0.0, 1.2, -1.1])[small] + np.where(wide % 2 == 0, 0.8, -0.8)
    y = np.sin(0.4 * raw[:, 0]) + signal + 0.05 * rng.standard_normal(n)
    return encoder, encoder.encode(raw), y


def _weights_constant(weights: np.ndarray, group: tuple[int, ...]) -> None:
    assert np.unique(weights[list(group)]).size == 1


def test_group_sobol_index_sees_category_effect() -> None:
    x, y = _mixed(1000)
    assert ms.group_sobol_index(x[:, 2:5], y) > 0.5
    assert ms.group_sobol_index(x[:, 2:5], np.random.default_rng(1).random(1000)) < 0.02
    assert ms.group_sobol_index(x[:5, 2:5], y[:5]) == 0.0
    assert ms.group_sobol_index(np.ones((50, 2)), y[:50]) == 0.0
    assert ms.null_sd(1000, 3) == pytest.approx(2.0 / 1000)


def test_dependence_weights_share_one_unscaled_weight_per_group() -> None:
    x, y = _mixed(1000)
    tied = ((2, 3, 4),)
    w = ms.dependence_weights(x, y, tied=tied)
    assert w[2] == w[3] == w[4]
    s = np.array([ms.sobol_index(x, y)[0], ms.group_sobol_index(x[:, 2:5], y)])
    np.testing.assert_allclose(
        w[[0, 2]] * [x[:, 0].var(), 1.0], 3 * s / s.sum(), rtol=1e-3
    )
    assert w[1] < 1e-3 * w[2]
    fallback = ms.dependence_weights(x, np.ones(1000), tied=tied)
    np.testing.assert_allclose(
        fallback, [1 / x[:, 0].var(), 1 / x[:, 1].var(), 1, 1, 1]
    )
    np.testing.assert_array_equal(
        ms.dependence_weights(x, y), ms.dependence_weights(x, y, tied=())
    )
    w_auto, gain = ms.auto_weights(x, y, 10, tied=tied)
    np.testing.assert_array_equal(w_auto, w)
    assert gain > 0


def test_encoded_categoricals_share_one_weight_per_variable() -> None:
    encoder, x, y = _encoded_mixed(800)
    assert encoder.styles == ("onehot", "code")
    assert x.tied_dims == encoder.tied_dims()
    assert x[:4].tied_dims == encoder.tied_dims()
    assert x[:, :1].tied_dims == ()
    w = ms.dependence_weights(x, y)
    for group in encoder.tied_dims():
        _weights_constant(w, group)
    assert w[2] > 10 * w[1]
    assert w[encoder.tied_dims()[1][0]] > 10 * w[1]
    plain = np.array(x, copy=True)
    untied = ms.dependence_weights(plain, y)
    assert np.unique(untied[list(encoder.tied_dims()[1])]).size > 1
    with pytest.raises(ValueError, match="categorical blocks"):
        ms.dependence_weights(x, y, tied=((0, 1),))
    np.testing.assert_array_equal(
        w, ms.dependence_weights(x, y, tied=encoder.tied_dims())
    )


def test_model_ties_encoded_categoricals(tmp_path) -> None:
    encoder, x, y = _encoded_mixed(400)
    model = EpistemicNearestNeighbors(
        x[:200],
        y[:200, None],
        weighting=True,
        work_dir=tmp_path,
    )
    assert model.tied_dims == encoder.tied_dims()
    model.add(x[200:], y[200:, None])
    metric = model.metric
    assert metric.uses_learned_metric
    for group in encoder.tied_dims():
        _weights_constant(metric.weights, group)
    copied = np.array(x[:30], copy=True)
    plain = EpistemicNearestNeighbors(copied, y[:30, None], work_dir=fresh_work_dir())
    assert plain.tied_dims == ()
    with pytest.raises(ValueError, match="categorical blocks"):
        EpistemicNearestNeighbors(
            x[:30],
            y[:30, None],
            tied_dims=[[0, 1]],
            weighting=True,
            work_dir=fresh_work_dir(),
        )


def test_auto_metric_uses_encoded_categorical_groups() -> None:
    encoder, x, y = _encoded_mixed(400)
    model = EpistemicNearestNeighbors(
        x[:200], y[:200, None], weighting=True, work_dir=fresh_work_dir()
    )
    assert model.tied_dims == encoder.tied_dims()
    model.add(x[200:], y[200:, None])
    scale = model._x_scale[0]
    for group in encoder.tied_dims():
        assert len(set(scale[list(group)])) == 1
    matched = EpistemicNearestNeighbors(
        x[:20],
        y[:20, None],
        tied_dims=encoder.tied_dims(),
        weighting=True,
        work_dir=fresh_work_dir(),
    )
    assert matched.tied_dims == encoder.tied_dims()


def test_validate_tied_dims() -> None:
    assert validate_tied_dims(None, 4) == ()
    assert validate_tied_dims([np.array([2, 3]), [0]], 4) == ((2, 3), (0,))
    with pytest.raises(TypeError):
        validate_tied_dims([[1.5]], 4)
    for bad, match in [
        ([[]], "non-empty"),
        ([[1, 4]], r"\[0, 4\)"),
        ([[-1]], r"\[0, 4\)"),
        ([[0, 1], [1, 2]], "disjoint"),
    ]:
        with pytest.raises(ValueError, match=match):
            validate_tied_dims(bad, 4)


def test_validate_tied_dims_without_width_only_checks_structure() -> None:
    assert validate_tied_dims([[0, 99], [5]]) == ((0, 99), (5,))
    for bad, match in [
        ([[]], "non-empty"),
        ([[-1]], r"\[0, 1\)"),
        ([[0, 99], [0]], "disjoint"),
    ]:
        with pytest.raises(ValueError, match=match):
            validate_tied_dims(bad)


def test_auto_metric_shares_one_weight_across_tied_dims(tmp_path) -> None:
    x, y = _mixed(600)
    model = EpistemicNearestNeighbors(
        x[:300],
        y[:300, None],
        tied_dims=[[2, 3, 4]],
        weighting=True,
        work_dir=tmp_path,
    )
    assert model.tied_dims == ((2, 3, 4),)
    model.add(x[300:], y[300:, None])
    assert model.metric.weights[2] == model.metric.weights[3] == model.metric.weights[4]
    scale = model._x_scale[0]
    q = x[:4] + 0.01
    for i in range(len(q)):
        d2 = (((x - q[i]) / scale) ** 2).sum(axis=1)
        np.testing.assert_array_equal(
            model.neighbors(q[i : i + 1], 5)[0], np.argsort(d2, kind="stable")[:5]
        )
    with pytest.raises(ValueError, match="disjoint"):
        EpistemicNearestNeighbors(
            x,
            y[:, None],
            tied_dims=[[2, 3], [3, 4]],
            weighting=True,
            work_dir=fresh_work_dir(),
        )


def test_auto_metric_ties_group_weights(tmp_path) -> None:
    x, y = _mixed(700)
    model = EpistemicNearestNeighbors(
        x[:50],
        y[:50, None],
        tied_dims=[[2, 3, 4]],
        weighting=True,
        work_dir=tmp_path,
    )
    for lo in range(50, 700, 50):
        model.add(x[lo : lo + 50], y[lo : lo + 50, None])
    metric = model.metric
    assert metric.uses_learned_metric
    w = metric.weights
    assert w[2] == w[3] == w[4] and w[2] > 1e3 * w[1]
    q = x[:3] + 0.01
    for i in range(len(q)):
        d2 = ((x - q[i]) ** 2) @ w
        np.testing.assert_array_equal(
            model.neighbors(q[i : i + 1], 5)[0], np.argsort(d2, kind="stable")[:5]
        )


def _rows(n=20, d=3):
    x = np.random.default_rng(0).random((n, d))
    return x, x.sum(axis=1, keepdims=True)


def test_explicit_ties_without_weighting_raise_and_leave_work_dir_untouched(tmp_path):
    x, y = _rows()
    work_dir = tmp_path / "w"
    with pytest.raises(ValueError, match="tied_dims requires weighting=True"):
        EpistemicNearestNeighbors(x, y, tied_dims=[[0, 1]], work_dir=work_dir)
    assert not work_dir.exists() or list(work_dir.iterdir()) == []


def test_optimizer_rejects_ties_without_weighting():
    from enn import ENNSurrogateConfig, create_optimizer, turbo_enn_config

    config = turbo_enn_config(enn=ENNSurrogateConfig(k=3, tied_dims=((0, 1),)))
    with pytest.raises(ValueError, match="tied_dims requires weighting=True"):
        create_optimizer(
            bounds=np.array([[0.0, 1.0]] * 3),
            config=config,
            seed=0,
            work_dir=fresh_work_dir(),
        )


@pytest.mark.parametrize("weighting", [False, True])
def test_categorical_rows_work_with_and_without_weighting(weighting):
    _encoder, x, y = _encoded_mixed(40)
    model = EpistemicNearestNeighbors(
        x, y[:, None], weighting=weighting, work_dir=fresh_work_dir()
    )
    assert len(model) == 40
    assert bool(model.tied_dims) is weighting


def test_encoded_view_finalized_without_source_drops_ties():
    from enn.enn.cat_ties import attach_tied_dims

    source = attach_tied_dims(np.eye(2), ((0, 1),))
    view = source[:1]
    view.__array_finalize__(None)
    assert view.tied_dims == ()
    assert source.tied_dims == ((0, 1),)
