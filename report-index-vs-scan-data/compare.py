import json
import os
import sys
import tempfile
import time

import numpy as np

REPO = os.environ.get("REPO", "/home/dsweet/projects/enn")
sys.path[:0] = [REPO, REPO + "/src"]
from evals.harness import lnn_scaling as h
from evals.harness.workloads import objective, queries

ENV = "ENN_EXACT_SCAN"
PATHS = {"scan": "always", "index": "never"}
WARM_REPS = 5
SHIFT_LO, SHIFT_HI = -0.5, 1.5

D, SEED, MAX_N, OUT = (
    int(sys.argv[1]),
    int(sys.argv[2]),
    int(float(sys.argv[3])),
    sys.argv[4],
)
GRID = [m * 10**e for e in range(3, 10) for m in (1, 3) if m * 10**e <= MAX_N]


def per_point(y, post):
    mu, se = np.asarray(post.mu).ravel(), np.asarray(post.se).ravel()
    y = np.asarray(y).ravel()
    sq = (mu - y) ** 2
    ll = -0.5 * np.log(2 * np.pi * se**2) - 0.5 * sq / se**2
    return sq, ll


def summary(y, sq, ll):
    return {"nrmse": float(np.sqrt(sq.mean()) / np.std(y)), "loglik": float(ll.mean())}


COLD_KEYS = (
    "post_s",
    "draw_s",
    "post_first_s",
    "draw_first_s",
    "post_major_faults",
    "post_dev_read_ios",
    "nrmse",
    "loglik",
)


def cold_row(path, q):
    return {
        f"{path}_cold_{k}"
        if k.endswith(("_s", "faults", "ios"))
        else f"{path}_harness_{k}": q[k]
        for k in COLD_KEYS
    }


def warm_row(run, path, x):
    row = {}
    for kind in ("post", "draw"):
        ts = []
        for _ in range(WARM_REPS):
            t1 = time.perf_counter()
            run.call(run.model, kind, x)
            ts.append(time.perf_counter() - t1)
        row[f"{path}_warm_{kind}_s"] = float(np.median(ts))
    return row


def measure_path(run, path, mode, sets, k):
    os.environ[ENV] = mode
    row = cold_row(path, run.query(run.params))
    row.update(warm_row(run, path, sets["heldout"][0]))
    pts, nbr = {}, {}
    for name, (x, y) in sets.items():
        sq, ll = per_point(y, run.call(run.model, "post", x))
        pts[name] = (sq, ll)
        row.update({f"{path}_{name}_{key}": v for key, v in summary(y, sq, ll).items()})
        nbr[name] = run.model.neighbors(x, k)
    return row, pts, nbr


def paired_diffs(name, index_pts, scan_pts):
    row = {}
    for metric, index_v, scan_v in zip(("sq", "ll"), index_pts, scan_pts):
        d = index_v - scan_v
        row[f"diff_{name}_{metric}_mean"] = float(d.mean())
        row[f"diff_{name}_{metric}_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
    return row


def compare_paths(sets, pts, nbr):
    row = {}
    for name, (_, y) in sets.items():
        a, b = nbr["scan"][name], nbr["index"][name]
        rec = [len(set(a[i]) & set(b[i])) / a.shape[1] for i in range(len(a))]
        row[f"recall_{name}"] = float(np.mean(rec))
        row.update(paired_diffs(name, pts["index"][name], pts["scan"][name]))
        row[f"{name}_ystd"] = float(np.std(y))
    return row


def grow(run, n):
    os.environ.pop(ENV, None)
    t0 = time.perf_counter()
    run.add_to(n)
    add_s = time.perf_counter() - t0
    run.params, fit_s = run.fit()
    return add_s, fit_s


def measure(run, cfg, n, shifted):
    add_s, fit_s = grow(run, n)
    x_ho, y_ho = queries(cfg.workload, run.num_rows(), cfg.num_test, "data", cfg.seed)
    sets = {"heldout": (x_ho, y_ho), "shifted": shifted}
    row = {
        "D": D,
        "seed": SEED,
        "n": n,
        "threshold": 51_200 // D,
        "add_s": add_s,
        "fit_s": fit_s,
    }
    pts, nbr = {}, {}
    for path, mode in PATHS.items():
        path_row, pts[path], nbr[path] = measure_path(run, path, mode, sets, cfg.k)
        row.update(path_row)
    os.environ.pop(ENV, None)
    row.update(compare_paths(sets, pts, nbr))
    row["mem_peak_mib"] = h.cgroup_mib("memory.peak")
    return row


def main():
    cfg = h.LnNConfig(
        pattern="uniform",
        num_dim=D,
        max_n=MAX_N,
        seed=SEED,
        io_pace=0,
        cold_queries=True,
        cold_reps=3,
        cold_idle_s=0.0,
    )
    rng = np.random.default_rng([SEED, 2718])
    x_sh = SHIFT_LO + (SHIFT_HI - SHIFT_LO) * rng.random((cfg.num_test, D))
    y_sh = objective(cfg.workload, x_sh, rng)
    os.environ.pop(ENV, None)
    with (
        tempfile.TemporaryDirectory(dir=os.environ.get("WORK", "/tmp")) as wd,
        open(OUT, "w") as f,
    ):
        run = h.LnNRun(cfg, wd)
        for n in GRID:
            row = measure(run, cfg, n, (x_sh, y_sh))
            print(json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
