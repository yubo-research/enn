import os

import numpy as np
import pytest

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams, PosteriorFlags
from evals.harness import lnn_scaling

PARAMS = ENNParams(
    k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
)


def _data(n, d, seed=0):
    x = np.random.default_rng(seed).random((n, d))
    return x, np.sin(6 * x[:, :1]) + 0.1 * x[:, 1:2], 0.01 + 0.01 * x[:, :1]


def _grown(x, y, yvar, **store):
    """Built from a batch, then one row at a time, then with one row's outputs replaced."""
    model = EpistemicNearestNeighbors(x[:50], y[:50], yvar[:50], **store)
    for i in range(50, len(x)):
        model.add(x[i : i + 1], y[i : i + 1], yvar[i : i + 1])
    model.replace_rows([3], [[9.0]], [[0.5]])
    return model


def _answers(model, q):
    flags = PosteriorFlags(exclude_nearest=True)
    plain = model.posterior(q, params=PARAMS)
    other = model.posterior(q, params=PARAMS, flags=flags)
    draws, idx = model.posterior_function_draw(q, params=PARAMS, function_seeds=[1, 2])
    return [plain.mu, plain.se, other.mu, other.se, draws, idx, model._x_scale]


# lsm scans every row of a store this small, so its answers are exact too.
@pytest.mark.parametrize("weighting", [False, True])
@pytest.mark.parametrize(("n", "d"), [(700, 4), (120, 300)])
def test_flat_predicts_exactly_like_lsm_on_a_small_store(tmp_path, n, d, weighting):
    data = _data(n, d)
    q = np.concatenate([data[0][:20], _data(20, d, seed=1)[0]])
    lsm = _grown(*data, weighting=weighting, work_dir=tmp_path / "lsm")
    flat = _grown(*data, weighting=weighting, backing_store="flat")
    assert (flat.backing_store, len(flat)) == ("flat", n)
    if weighting:
        assert np.ptp(flat._x_scale) > 0, "the test needs a learned metric"
    for got, want in zip(_answers(flat, q), _answers(lsm, q), strict=True):
        np.testing.assert_array_equal(got, want)


IN_MEMORY = pytest.mark.parametrize("store", ["flat", "hnsw"])


def _open_files():
    links = (f"/proc/self/fd/{fd}" for fd in os.listdir("/proc/self/fd"))
    return sorted(os.readlink(link) for link in links if os.path.lexists(link))


@IN_MEMORY
def test_an_in_memory_store_creates_no_file_and_opens_none(
    tmp_path, monkeypatch, store
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    x, y, yvar = _data(120, 300)
    before = _open_files()
    model = _grown(x, y, yvar, weighting=True, backing_store=store)
    _answers(model, x[:10])
    assert np.ptp(model._x_scale) > 0, "the test needs a learned metric"
    assert _open_files() == before
    del model
    assert os.listdir(tmp_path) == []


@IN_MEMORY
def test_an_in_memory_store_takes_no_work_dir_and_cannot_be_saved(tmp_path, store):
    x, y, _ = _data(20, 2)
    with pytest.raises(TypeError, match="takes no work_dir"):
        EpistemicNearestNeighbors(x, y, work_dir=tmp_path / "w", backing_store=store)
    assert not (tmp_path / "w").exists()
    model = EpistemicNearestNeighbors(x, y, backing_store=store)
    with pytest.raises(ValueError, match="cannot be saved"):
        model.persist_index_to_disk()
    for on_disk in ("lsm", "diskann"):
        with pytest.raises(TypeError, match="requires work_dir"):
            EpistemicNearestNeighbors(x, y, backing_store=on_disk)


@IN_MEMORY
def test_scaling_harness_gives_an_in_memory_store_no_directory(tmp_path, store):
    config = lnn_scaling.LnNConfig(backing_store=store, num_dim=3, max_n=10)
    assert config.model_name == f"LNN_{store}"
    run = lnn_scaling.LnNRun(config, str(tmp_path))
    row = run.checkpoint(10)
    assert (run.model.backing_store, row["n"]) == (store, 10)
    assert not [p for p in tmp_path.rglob("*") if "LNN" in p.name]
