import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

import enn
from enn import EpistemicNearestNeighbors

# Enough rows (in adds of 1,000) that the index spills runs to disk before the
# writer is killed; 30,000 rows leave index/ empty.
_CHILD_ROWS = 100_000

_CHILD = textwrap.dedent(
    f"""
    import sys, time
    import numpy as np
    from enn import EpistemicNearestNeighbors
    x = np.random.default_rng(0).random(({_CHILD_ROWS}, 3))
    model = EpistemicNearestNeighbors(x[:1000], x[:1000, :1], work_dir=sys.argv[1])
    for i in range(1000, {_CHILD_ROWS}, 1000):
        model.add(x[i : i + 1000], x[i : i + 1000, :1])
    print("ready", flush=True)
    time.sleep(600)
    """
)


def _kill_writer_with_runs_on_disk(work_dir):
    source_root = str(Path(enn.__file__).resolve().parents[1])
    path = os.pathsep.join(p for p in (source_root, os.environ.get("PYTHONPATH")) if p)
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(work_dir)],
        env={**os.environ, "PYTHONPATH": path},
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait()


def _run_files(index_dir):
    return {n for n in os.listdir(index_dir) if n.startswith("lsm_")}


def _manifest_files(index_dir):
    manifest = json.loads((index_dir / "lnn_manifest.json").read_text())
    names = set()
    for run in (r for level in manifest["levels"] for r in level):
        nodes, leaves = run["nodes_name"], run["leaves_name"]
        coords = leaves.rsplit(".", 1)[0] + ".coords"
        names |= {leaves, coords, nodes, nodes + ".blk", nodes + ".cells"}
    return names


def test_reopen_after_killed_writer_removes_its_run_files(tmp_path):
    work_dir = tmp_path / "store"
    index_dir = work_dir / "index"
    _kill_writer_with_runs_on_disk(work_dir)
    left_by_crash = _run_files(index_dir)
    assert left_by_crash, "precondition: the killed writer left run files on disk"

    model = EpistemicNearestNeighbors.open(work_dir)
    assert len(model) == _CHILD_ROWS
    x = np.random.default_rng(1).random((10, 3))
    model.add(x, x[:, :1])
    model.persist_index_to_disk()
    del model

    unreferenced = _run_files(index_dir) - _manifest_files(index_dir)
    assert not unreferenced, (
        f"{len(unreferenced)} run files in index/ are not in the manifest after reopen "
        f"(the killed writer left {len(left_by_crash)}): {sorted(unreferenced)[:6]}"
    )
