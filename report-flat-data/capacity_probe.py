import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from enn import set_memory_limit
from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams
from ops import cgroup

BATCH_VALUES = 100_000


def fill(dim, weighting, store):
    set_memory_limit(cgroup.EVAL_MEMORY_BYTES)
    rng = np.random.default_rng(0)
    model = EpistemicNearestNeighbors(
        np.zeros((0, dim)),
        np.zeros((0, 1)),
        backing_store=store,
        weighting=weighting,
    )
    params = ENNParams(10, 1.0, 0.1)
    report_at = 0
    while True:
        x = rng.random((max(1, BATCH_VALUES // dim), dim))
        model.add(x, x[:, :1])
        if len(model) >= report_at:
            model.posterior(x[:100], params=params)
            print(len(model), flush=True)
            report_at = len(model) * 1.01


def main(argv):
    if "--inside" in argv:
        fill(int(argv[0]), argv[1] == "weighting", *argv[2:-1] or ["flat"])
    command = [sys.executable, str(Path(__file__).resolve()), *argv, "--inside"]
    scoped = cgroup.scope_command(command, env=cgroup.SINGLE_THREAD_ENV)
    done = subprocess.run(scoped, check=False, capture_output=True, text=True)
    last = done.stdout.split()[-1]
    print(f"D={' '.join(argv)} rows={last} exit={done.returncode}", flush=True)


main(sys.argv[1:])
