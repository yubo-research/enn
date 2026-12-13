import json
import os
import sys
import tempfile

import numpy as np

REPO = os.environ.get("REPO", "/home/dsweet/projects/enn")
sys.path[:0] = [REPO, REPO + "/src", os.path.dirname(os.path.abspath(__file__))]
from enn.enn.enn_fitter import ENNStatefulFitter
from evals.harness import lnn_scaling as h
from evals.harness.workloads import objective, queries

ENV, PATHS = "ENN_EXACT_SCAN", {"scan": "always", "index": "never"}
D, SEED, MAX_N, OUT = (
    int(sys.argv[1]),
    int(sys.argv[2]),
    int(float(sys.argv[3])),
    sys.argv[4],
)
GRID = [m * 10**e for e in range(3, 10) for m in (1, 3) if m * 10**e <= MAX_N]


def per_point(y, post):
    mu, se, y = (np.asarray(a).ravel() for a in (post.mu, post.se, y))
    sq = (mu - y) ** 2
    return sq, -0.5 * np.log(2 * np.pi * se**2) - 0.5 * sq / se**2


def fit_and_score(run, cfg, fseed, path, sets):
    fitter = ENNStatefulFitter(k=cfg.k, seed=fseed)
    run.params = fitter.ask(
        run.model,
        num_fit_candidates=cfg.num_fit_candidates,
        num_fit_samples=cfg.num_fit_samples,
        affine_calibrate=True,
    )
    row, pts = {}, {}
    for name, (x, y) in sets.items():
        sq, ll = per_point(y, run.call(run.model, "post", x))
        pts[name] = (sq, ll)
        row[f"{path}_{name}_nrmse"] = float(np.sqrt(sq.mean()) / np.std(y))
        row[f"{path}_{name}_loglik"] = float(ll.mean())
    return row, pts


def index_minus_scan(name, pts):
    row = {}
    for j, m in enumerate(("sq", "ll")):
        d = pts["index"][name][j] - pts["scan"][name][j]
        row[f"diff_{name}_{m}_mean"] = float(d.mean())
        row[f"diff_{name}_{m}_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
    return row


def measure(run, cfg, fseed, n, shifted):
    os.environ.pop(ENV, None)
    run.add_to(n)
    x_ho, y_ho = queries(cfg.workload, run.num_rows(), cfg.num_test, "data", cfg.seed)
    sets = {"heldout": (x_ho, y_ho), "shifted": shifted}
    row, pts = {"D": D, "seed": SEED, "n": n}, {}
    for path, mode in PATHS.items():
        os.environ[ENV] = mode
        path_row, pts[path] = fit_and_score(run, cfg, fseed, path, sets)
        row.update(path_row)
    os.environ.pop(ENV, None)
    for name in sets:
        row.update(index_minus_scan(name, pts))
    return row


def main():
    cfg = h.LnNConfig(pattern="uniform", num_dim=D, max_n=MAX_N, seed=SEED, io_pace=0)
    rng = np.random.default_rng([SEED, 2718])
    x_sh = -0.5 + 2.0 * rng.random((cfg.num_test, D))
    y_sh = objective(cfg.workload, x_sh, rng)
    fseed = int(np.random.default_rng(SEED + 1).integers(2**63 - 1))
    with (
        tempfile.TemporaryDirectory(dir=os.environ.get("WORK", "/tmp")) as wd,
        open(OUT, "w") as f,
    ):
        run = h.LnNRun(cfg, wd)
        for n in GRID:
            row = measure(run, cfg, fseed, n, (x_sh, y_sh))
            print(json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
