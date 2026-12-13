import json
import os
import sys
import tempfile
import time

import numpy as np

REPO = os.environ.get("REPO", "/home/dsweet/projects/enn")
sys.path[:0] = [REPO, REPO + "/src"]
from evals.harness import lnn_scaling as h
from evals.harness.workloads import queries

D, OUT = int(sys.argv[1]), sys.argv[2]
COLD = len(sys.argv) > 3 and sys.argv[3] == "cold"
THR = 51_200 // D
GRID = sorted(
    {
        300,
        1000,
        1500,
        2000,
        2500,
        3000,
        3500,
        4000,
        4500,
        THR - 100,
        THR,
        THR + 1,
        THR + 100,
        6000,
        8000,
        10000,
        30000,
    }
)
COLD_KEYS = (
    "post_s",
    "draw_s",
    "post_major_faults",
    "post_dev_read_ios",
    "post_per_point_read_bytes",
)


def warm_ms(run, kind, x):
    ts = []
    for _ in range(7):
        t0 = time.perf_counter()
        run.call(run.model, kind, x)
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def measure(run, cfg, n):
    run.add_to(n)
    run.params, _ = run.fit()
    x, _ = queries(cfg.workload, run.num_rows(), cfg.num_test, "data", cfg.seed)
    row = {"D": D, "n": n, "exact_threshold": THR}
    for kind in ("post", "draw"):
        row[f"{kind}_warm_ms"] = warm_ms(run, kind, x)
    if COLD:
        q = run.query(run.params)
        for k in COLD_KEYS:
            row["cold_" + k] = q[k]
    return row


def main():
    cfg = h.LnNConfig(
        pattern="uniform",
        num_dim=D,
        max_n=max(GRID),
        io_pace=0,
        cold_queries=COLD,
        cold_reps=3,
        cold_idle_s=0.0,
    )
    with (
        tempfile.TemporaryDirectory(dir=os.environ.get("WORK", "/tmp")) as wd,
        open(OUT, "w") as f,
    ):
        run = h.LnNRun(cfg, wd)
        for n in GRID:
            row = measure(run, cfg, n)
            print(json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
