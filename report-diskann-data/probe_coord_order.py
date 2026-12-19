import sys
import tempfile

import numpy as np

sys.path.insert(0, "/home/dsweet/projects/enn/evals/harness")
from workloads import NUM_RELEVANT, Workload, queries, rows

from enn.enn.enn_class import EpistemicNearestNeighbors

d, n, kind, k = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], 10
w = Workload(kind=kind, num_dim=d, seed=0)
X = np.concatenate([x for _, x, _ in rows(w, 0, n)])
Y = np.concatenate([y for _, _, y in rows(w, 0, n)])
Y = Y[:, None] if Y.ndim == 1 else Y
xq, yq = queries(w, n, 200, "data", 0)
yq = yq[:, None] if yq.ndim == 1 else yq
rev = len(sys.argv) > 4 and sys.argv[4] == "reverse"
if rev:
    X, xq = X[:, ::-1].copy(), xq[:, ::-1].copy()
sq = (X**2).sum(1)


def dist2(q):
    return sq[None] - 2 * q @ X.T + (q**2).sum(1)[:, None]


truth = np.concatenate(
    [np.argsort(dist2(xq[i : i + 10]), 1)[:, :k] for i in range(0, len(xq), 10)]
)
rel = slice(d - min(NUM_RELEVANT, d), d) if rev else slice(0, min(NUM_RELEVANT, d))


def report(name, nb):
    nb = np.asarray(nb)
    full = np.sqrt(((xq[:, None] - X[nb]) ** 2).sum(-1)).mean()
    r = np.sqrt(((xq[:, None, rel] - X[nb][:, :, rel]) ** 2).sum(-1)).mean()
    rec = np.mean([len(set(a) & set(b)) / k for a, b in zip(nb, truth)])
    pred = Y[nb][:, :, 0].mean(1)
    nrmse = np.sqrt(np.mean((pred - yq[:, 0]) ** 2)) / yq[:, 0].std()
    print(
        f"{name:8s} d={d} n={n} {kind} rev={rev} recall={rec:.3f} full={full:.3f} relevant={r:.3f} knnmean_nrmse={nrmse:.3f}",
        flush=True,
    )


report("exact", truth)
for bs in ("lsm", "diskann"):
    with tempfile.TemporaryDirectory(dir="/tmp/dachk") as t:
        m = EpistemicNearestNeighbors(X[:0], Y[:0], work_dir=f"{t}/m", backing_store=bs)
        for i in range(0, n, 1000):
            m.add(X[i : i + 1000], Y[i : i + 1000])
        report(bs, m.neighbors(xq, k))
