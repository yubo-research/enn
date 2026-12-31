import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from enn._rust import needs_work_dir
from enn.enn.enn_class import EpistemicNearestNeighbors
from evals.harness.workloads import Workload, queries, rows

K, NUM_QUERIES, BATCH_ROWS = 10, 200, 1000
SIZES = ((10, 10**6), (100, 10**5), (1000, 10**4))
KINDS = {"uniform": "uniform", "optimizer": "trajectory"}


def nearest_by_sorting(x, q):
    out = np.empty((len(q), K), dtype=int)
    for i, point in enumerate(q):
        d2 = ((x - point) ** 2).sum(1)
        out[i] = np.lexsort((np.arange(len(x)), d2))[:K]
    return out


def problem(kind, dim, n):
    w = Workload(kind=kind, num_dim=dim, seed=0)
    parts = [(x, y) for _, x, y in rows(w, 0, n)]
    x, y = (np.concatenate(p) for p in zip(*parts, strict=True))
    return x, y, *queries(w, n, NUM_QUERIES, "data", 0)


def nearest_by_store(store, x, y, q):
    with tempfile.TemporaryDirectory() as tmp:
        where = {"work_dir": f"{tmp}/w"} if needs_work_dir(store) else {}
        model = EpistemicNearestNeighbors(x[:0], y[:0], backing_store=store, **where)
        for i in range(0, len(x), BATCH_ROWS):
            model.add(x[i : i + BATCH_ROWS], y[i : i + BATCH_ROWS])
        return model.neighbors(q, K)


def compare(data):
    x, y, q, qy = data
    true = nearest_by_sorting(x, q)
    for store in sys.argv[2:] or ("flat", "lsm"):
        found = nearest_by_store(store, x, y, q)
        hits = [len(set(a) & set(b)) for a, b in zip(found, true, strict=True)]
        err = y[found, 0].mean(1) - qy[:, 0]
        yield {
            "store": store,
            "recall": sum(hits) / true.size,
            "same_order": bool(np.array_equal(found, true)),
            "nrmse": float(np.sqrt((err**2).mean()) / qy.std()),
        }


def reversed_coordinates(data):
    x, y, q, qy = data
    return x[:, ::-1].copy(), y, q[:, ::-1].copy(), qy


def results():
    for dim, n in SIZES:
        for pattern, kind in KINDS.items():
            data = problem(kind, dim, n)
            orders = {"as given": data, "reversed": reversed_coordinates(data)}
            for order, ordered in orders.items():
                case = {"dim": dim, "n": n, "pattern": pattern, "order": order}
                yield from ({**case, **row} for row in compare(ordered))


def main(path):
    with open(path, "w", encoding="utf-8") as f:
        for row in results():
            print(json.dumps(row), file=f, flush=True)


main(sys.argv[1])
