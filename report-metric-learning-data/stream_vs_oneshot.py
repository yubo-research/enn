import sys
import tempfile

import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors as E
from evals.harness.metric_12d import make_data

K = 10


def recall(m, x, q):
    s = np.asarray(m._x_scale).ravel()
    got = m.neighbors(q, K)
    xs = x / s
    qs = q / s
    d = ((qs[:, None] - xs[None]) ** 2).sum(-1)
    bf = np.argpartition(d, K, axis=1)[:, :K]
    return np.mean([len(set(a) & set(b)) / K for a, b in zip(got, bf)])


n = int(sys.argv[1])
x, y = make_data(n, np.random.default_rng(0))
q, _ = make_data(200, np.random.default_rng(1))
m = E(x[:0], y[:0], weighting=True, work_dir=tempfile.mkdtemp())
for s in range(0, n, 500):
    m.add(x[s : s + 500], y[s : s + 500])
print("streamed", recall(m, x, q))
m2 = E(x, y, weighting=True, work_dir=tempfile.mkdtemp())
print("one call", recall(m2, x, q))
m3 = E(x, y, weighting=False, work_dir=tempfile.mkdtemp())
print("unweighted one call (recall under unit scale)", recall(m3, x, q))
