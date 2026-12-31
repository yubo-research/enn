import subprocess
import sys

import numpy as np
import pytest

import enn
from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams

PARAMS = ENNParams(
    k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
)
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _default_limit_afterwards():
    yield
    enn.set_memory_limit(None)


def _data(n, d, seed=0):
    x = np.random.default_rng(seed).random((n, d))
    return x, np.sin(6 * x[:, :1])


def test_the_limit_is_set_at_runtime_and_has_a_default():
    default = enn.memory_limit()
    with open("/proc/meminfo", encoding="ascii") as f:
        ram = int(f.readline().split()[1]) * 1024
    assert 0 < default <= ram // 2
    enn.set_memory_limit(123 * MIB)
    assert enn.memory_limit() == 123 * MIB
    with pytest.raises(ValueError, match="positive"):
        enn.set_memory_limit(0)
    assert enn.memory_limit() == 123 * MIB
    enn.set_memory_limit(None)
    assert enn.memory_limit() == default


@pytest.mark.parametrize(("store", "bytes_per_value"), [("flat", 12), ("hnsw", 8)])
@pytest.mark.parametrize("weighting", [False, True])
def test_a_store_in_memory_reports_its_bytes_and_refuses_rows_beyond_the_limit(
    weighting, store, bytes_per_value
):
    x, y = _data(400, 300)
    model = EpistemicNearestNeighbors(
        x[:50], y[:50], backing_store=store, weighting=weighting
    )
    bytes_per_row = 300 * bytes_per_value + 8
    assert model.index_memory_bytes() >= 50 * bytes_per_row
    limit = enn.memory_in_use() + 64 * bytes_per_row
    enn.set_memory_limit(limit)
    before = model.posterior(x[:9], params=PARAMS)
    with pytest.raises(MemoryError, match="set_memory_limit"):
        model.add(x[50:], y[50:])
    assert len(model) == 50
    assert enn.memory_in_use() <= limit
    np.testing.assert_array_equal(model.posterior(x[:9], params=PARAMS).mu, before.mu)
    enn.set_memory_limit(None)
    model.add(x[50:], y[50:])
    assert len(model) == 400
    assert model.index_memory_bytes() >= 400 * bytes_per_row


def test_lsm_keeps_working_and_answers_alike_when_no_memory_is_left_for_its_cache(
    tmp_path,
):
    x, y = _data(40_000, 3)
    model = EpistemicNearestNeighbors(x, y, work_dir=tmp_path / "w")
    enn.set_memory_limit(1)
    limited = [model.neighbors(x[:200], 5) for _ in range(3)]
    held = model.index_memory_bytes()
    enn.set_memory_limit(None)
    unlimited = [model.neighbors(x[:200], 5) for _ in range(3)]
    np.testing.assert_array_equal(limited, unlimited)
    assert model.index_memory_bytes() > held


FILL = """
import sys
import numpy as np
import enn
store, weighting = sys.argv[1], sys.argv[2] == "True"
d, batch, mib = map(int, sys.argv[3:])
model = enn.EpistemicNearestNeighbors(
    np.zeros((0, d)), np.zeros((0, 1)), backing_store=store, weighting=weighting
)
rng = np.random.default_rng(0)
limit = enn.memory_in_use() + mib * 2**20
enn.set_memory_limit(limit)
def bytes_of(field):
    status = open("/proc/self/status").read()
    return int(status.split(field + ":")[1].split()[0]) * 1024
start = bytes_of("VmRSS")
open("/proc/self/clear_refs", "w").write("5")
try:
    while True:
        x = rng.random((batch, d))
        model.add(x, x[:, :1])
except MemoryError:
    print(len(model), bytes_of("VmHWM") - start, limit)
"""


@pytest.mark.parametrize(
    ("store", "bytes_per_value", "fill"),
    [
        ("flat", 12, (False, 1000, 20, 32)),
        ("flat", 12, (True, 300, 300, 20)),
        ("hnsw", 8, (False, 1000, 20, 10)),
        ("hnsw", 8, (True, 10, 1000, 3)),
    ],
)
def test_the_process_stays_within_the_limit_it_was_given(store, bytes_per_value, fill):
    out = subprocess.run(
        [sys.executable, "-c", FILL, *map(str, (store, *fill))],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows, grown, limit = map(int, out.split())
    weighting, d, _, mib = fill
    if not weighting:
        assert rows * d * bytes_per_value > 0.8 * limit, "most of the limit is usable"
    assert grown < limit + min(6, mib // 2) * MIB, f"{rows} rows"
