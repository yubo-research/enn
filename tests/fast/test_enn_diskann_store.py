import numpy as np
import pytest

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams
from evals.harness.lnn_scaling import LnNConfig


def _data(n, d, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, d))
    y = np.sin(6 * x[:, :1])
    return x, y


def test_diskann_store_matches_lsm_predictions_and_reopens(tmp_path):
    x, y = _data(600, 3)
    q = np.random.default_rng(1).random((40, 3))
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
    )
    mu = {}
    for store in ("lsm", "diskann"):
        model = EpistemicNearestNeighbors(
            x[:1], y[:1], work_dir=tmp_path / store, backing_store=store
        )
        model.add(x[1:], y[1:])
        del model
        model = EpistemicNearestNeighbors.open(tmp_path / store)
        assert model.backing_store == store
        assert len(model) == len(x)
        mu[store] = np.asarray(model.posterior(q, params=params).mu)
    np.testing.assert_allclose(mu["diskann"], mu["lsm"])


def test_diskann_store_refuses_metric_learning_with_an_explanation(tmp_path):
    x, y = _data(20, 2)
    with pytest.raises(ValueError, match="does not support metric learning"):
        EpistemicNearestNeighbors(
            x, y, work_dir=tmp_path / "w", weighting=True, backing_store="diskann"
        )
    with pytest.raises(ValueError, match="backing_store must be"):
        EpistemicNearestNeighbors(x, y, work_dir=tmp_path / "v", backing_store="btree")


def test_scaling_harness_names_diskann_runs_and_rejects_unknown_stores():
    assert LnNConfig(weighting=False, backing_store="diskann").model_name.endswith(
        "_diskann"
    )
    assert not LnNConfig().model_name.endswith("_diskann")
    with pytest.raises(ValueError):
        LnNConfig(backing_store="btree")
