import os

import numpy as np
import pytest

import enn

BOUNDS = np.array([[0.0, 1.0], [-1.0, 1.0]])


@pytest.fixture(autouse=True)
def _default_limit_afterwards():
    yield
    enn.set_memory_limit(None)


def _optimizer(backing_store, work_dir=None, weighting=False, **config):
    surrogate = enn.ENNSurrogateConfig(
        k=3, weighting=weighting, backing_store=backing_store
    )
    return enn.create_optimizer(
        bounds=BOUNDS,
        config=enn.turbo_enn_config(enn=surrogate, num_init=4, **config),
        seed=3,
        work_dir=work_dir,
    )


def _objective(x):
    return -np.sum((x - 0.3) ** 2, axis=1, keepdims=True)


def _run(optimizer, rounds):
    asked, sizes = [], []
    for _ in range(rounds):
        x = optimizer.ask(2)
        optimizer.tell(x, _objective(x))
        asked.append(x)
        sizes.append(len(optimizer.x_obs))
    return np.concatenate(asked), sizes


# lsm scans every row of a store this small, so its neighbours are exact too.
@pytest.mark.parametrize("weighting", [False, True])
def test_a_flat_run_proposes_like_an_lsm_run_and_saves_nothing(
    tmp_path, monkeypatch, weighting
):
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    lsm = _optimizer("lsm", tmp_path / "lsm", weighting)
    flat = _optimizer("flat", weighting=weighting)
    rounds = 60
    want, got = _run(lsm, rounds), _run(flat, rounds)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(flat.best_y, lsm.best_y)
    assert os.listdir() == []


def test_a_flat_run_restarts_like_an_lsm_run_and_frees_the_old_rows(tmp_path):
    lengths = enn.TRLengthConfig(length_init=0.015, length_min=0.01, length_max=0.02)
    region = enn.TurboTRConfig(length=lengths)
    lsm = _optimizer("lsm", tmp_path / "lsm", trust_region=region)
    flat = _optimizer("flat", trust_region=region)
    want, got = _run(lsm, 60), _run(flat, 60)
    assert min(np.diff(want[1])) < 0, "premise: the run restarts"
    np.testing.assert_array_equal(got[0], want[0])
    assert got[1] == want[1]


@pytest.mark.parametrize("store", ["flat", "hnsw"])
@pytest.mark.parametrize("weighting", [False, True])
def test_a_tell_beyond_the_memory_limit_is_refused_and_can_be_repeated(
    weighting, store
):
    limited, free = (_optimizer(store, weighting=weighting) for _ in range(2))
    for refused in (True, False, True, True):
        x = limited.ask(40)
        np.testing.assert_array_equal(x, free.ask(40))
        if refused:
            enn.set_memory_limit(1)
            with pytest.raises(MemoryError):
                limited.tell(x, _objective(x))
            enn.set_memory_limit(None)
        limited.tell(x, _objective(x))
        free.tell(x, _objective(x))
    np.testing.assert_array_equal(limited.ask(2), free.ask(2))


def test_the_store_and_the_work_dir_must_agree(tmp_path):
    with pytest.raises(TypeError, match="requires work_dir"):
        _optimizer("lsm")
    for store in ("flat", "hnsw"):
        with pytest.raises(TypeError, match="takes no work_dir"):
            _optimizer(store, tmp_path / "w")
    with pytest.raises(ValueError, match="not 'diskann'"):
        _optimizer("diskann", tmp_path / "w")
    with pytest.raises(ValueError, match="backing_store must be"):
        _optimizer("btree")
    assert not (tmp_path / "w").exists()
