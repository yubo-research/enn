from __future__ import annotations

import numpy as np
import pytest

from enn import (
    ENNFitConfig,
    ENNSurrogateConfig,
    Optimizer,
    create_optimizer,
    lhd_only_config,
    turbo_enn_config,
    turbo_zero_config,
)
from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.metric_stream import auto_weights

NUM_DIM = 4
BOUNDS = np.array([[-2.0, 3.0], [4.0, 14.0], [-8.0, -6.0], [1.0, 2.0]])


def _enn_config(weighting: bool):
    enn = ENNSurrogateConfig(
        k=5, fit=ENNFitConfig(num_fit_samples=5), weighting=weighting
    )
    return turbo_enn_config(enn=enn, num_init=4)


def _tell_x0_only(optimizer, n: int = 160, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = BOUNDS[:, 0] + rng.random((n, NUM_DIM)) * (BOUNDS[:, 1] - BOUNDS[:, 0])
    y = np.sin(2.0 * x[:, :1])
    optimizer.tell(x, y)
    return x, y


@pytest.mark.parametrize(
    "config",
    [
        _enn_config(weighting=False),
        lhd_only_config(num_init=4),
        turbo_zero_config(num_init=4),
    ],
    ids=["enn-unweighted", "lhd-only", "zero"],
)
def test_optimizer_lengthscales_are_none_without_learned_weights(tmp_path, config):
    optimizer = create_optimizer(bounds=BOUNDS, config=config, seed=0, work_dir=tmp_path)
    assert optimizer.lengthscales is None
    _tell_x0_only(optimizer)
    assert optimizer.lengthscales is None


def test_weighted_optimizer_lengthscales_before_tell_and_before_auto_learns(tmp_path):
    optimizer = create_optimizer(
        bounds=BOUNDS, config=_enn_config(True), seed=0, work_dir=tmp_path
    )
    assert optimizer.lengthscales is None
    _tell_x0_only(optimizer, n=20)
    np.testing.assert_allclose(optimizer.lengthscales, np.ones(NUM_DIM), atol=1e-12)


def test_weighted_optimizer_lengthscales_shrink_the_relevant_dimension(tmp_path):
    optimizer = create_optimizer(
        bounds=BOUNDS, config=_enn_config(True), seed=0, work_dir=tmp_path / "run"
    )
    x, y = _tell_x0_only(optimizer)
    ls = optimizer.lengthscales
    x_unit = (x - BOUNDS[:, 0]) / (BOUNDS[:, 1] - BOUNDS[:, 0])
    weights, _ = auto_weights(x_unit, y, 5)
    absolute = 1.0 / np.sqrt(weights)
    np.testing.assert_allclose(ls, absolute / np.exp(np.mean(np.log(absolute))), rtol=1e-12)
    assert ls.shape == (NUM_DIM,)
    assert np.all(ls > 0)
    assert int(np.argmin(ls)) == 0 and ls[0] < 0.5 * ls[1:].min()
    assert abs(np.sum(np.log(ls))) < 1e-12
    del optimizer
    reopened = Optimizer.open(tmp_path / "run")
    np.testing.assert_array_equal(reopened.lengthscales, ls)


def _stream_model(tmp_path, n: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3)) * np.array([1.0, 3.0, 3.0])
    y = (np.sin(6.0 * x[:, 0]) + np.sin(2.0 * x[:, 1]))[:, None]
    model = EpistemicNearestNeighbors(x[:50], y[:50], weighting=True, work_dir=tmp_path)
    for lo in range(50, n, 50):
        model.add(x[lo : lo + 50], y[lo : lo + 50])
    return model


def test_metric_lengthscales_are_inverse_sqrt_weights_and_follow_input_range(tmp_path):
    metric = _stream_model(tmp_path).metric
    assert metric.uses_learned_metric
    np.testing.assert_allclose(metric.lengthscales, 1.0 / np.sqrt(metric.weights))
    # x1 matters as much as x0 but spans 3x the range, so its lengthscale is ~3x
    # (not 9x, which would be the ratio of 1/w).
    ratio = metric.lengthscales[1] / metric.lengthscales[0]
    assert 2.5 < ratio < 3.6, ratio
    # x2 is inert, so its lengthscale is far longer than either relevant one.
    assert metric.lengthscales[2] > 10.0 * metric.lengthscales[1]


def test_metric_forwards_snapshot_attributes_and_reports_unknown_names(tmp_path):
    metric = _stream_model(tmp_path, n=50).metric
    assert metric.__getattr__("num_seen") == 50
    with pytest.raises(AttributeError, match="no attribute 'missing_field'"):
        _ = metric.missing_field
