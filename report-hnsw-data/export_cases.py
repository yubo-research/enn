import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from enn.enn.enn_class import EpistemicNearestNeighbors
from evals.harness.workloads import Workload, queries, rows

SIZES = {10: (10**5, 10**6), 100: (10**4, 10**5), 1000: (10**3, 10**4)}
KINDS = {"uniform": "uniform", "optimizer": "trajectory"}
NUM_QUERIES = 300
ADDED_ROWS = 1000


def data(kind, dim, n):
    w = Workload(kind=kind, num_dim=dim, seed=0)
    parts = [(x, y) for _, x, y in rows(w, 0, n)]
    x, y = (np.concatenate(p) for p in zip(*parts, strict=True))
    return x, y, *queries(w, n, NUM_QUERIES, "data", 0)


def learned_scales(x, y):
    model = EpistemicNearestNeighbors(
        x[:0], y[:0], backing_store="flat", weighting=True
    )
    scales = {}
    for i in range(0, len(x), ADDED_ROWS):
        model.add(x[i : i + ADDED_ROWS], y[i : i + ADDED_ROWS])
        scales[len(model)] = model._x_scale
    return scales


def export(out, pattern, dim, n):
    x, y, q, qy = data(KINDS[pattern], dim, n)
    scales = learned_scales(x, y)
    before = scales[max((s for s in scales if s <= n / 1.3), default=n)]
    folder = out / f"{pattern}_d{dim}_n{n}"
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"x": x, "y": y, "q": q, "qy": qy, "scale": scales[n], "before": before}
    for name, values in arrays.items():
        np.ascontiguousarray(values, dtype=np.float64).tofile(folder / f"{name}.bin")
    (folder / "shape.json").write_text(json.dumps([n, dim, NUM_QUERIES]))


def main(out):
    for dim, sizes in SIZES.items():
        for n in sizes:
            for pattern in KINDS:
                export(Path(out), pattern, dim, n)


if __name__ == "__main__":
    main(sys.argv[1])
