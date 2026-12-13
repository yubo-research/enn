import json
import sys
import tempfile
import time

import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors as E
from enn.enn.enn_fitter import ENNStatefulFitter
from evals.harness.metric_12d import make_data
from evals.harness.metrics import predictive_loglik, rmse
from ops.stress import DRAW_FLAGS

tag, scratch = sys.argv[1], sys.argv[2]
K = 10
out = []


def recall(m, x, q):
    s = np.asarray(m._x_scale).ravel()
    got = m.neighbors(q, K)
    xs = x / s
    qs = q / s
    rec = []
    for i in range(0, len(q), 100):
        d = ((qs[i : i + 100, None] - xs[None]) ** 2).sum(-1)
        bf = np.argpartition(d, K, axis=1)[:, :K]
        rec += [len(set(a) & set(b)) / K for a, b in zip(got[i : i + 100], bf)]
    return float(np.mean(rec)), float(s.max() / s.min())


def evaluate(m, x, q, yq, scen, n, *, add_s, lat=()):
    params = ENNStatefulFitter(k=K, seed=1).ask(
        m, num_fit_candidates=100, num_fit_samples=100
    )
    t0 = time.perf_counter()
    post = m.posterior(q, params=params, flags=DRAW_FLAGS)
    qs = time.perf_counter() - t0
    rec, ratio = recall(m, x[:n], q[:300])
    r = {
        "tag": tag,
        "scen": scen,
        "n": n,
        "nrmse": rmse(yq, post.mean()) / float(np.std(yq)),
        "loglik": float(predictive_loglik(post, yq)),
        "add_s": add_s,
        "query_s": qs,
        "recall": rec,
        "scale_ratio": ratio,
        "add_p50_ms": 1e3 * float(np.median(lat)) if len(lat) else None,
        "add_max_ms": 1e3 * float(np.max(lat)) if len(lat) else None,
    }
    out.append(r)
    print(json.dumps(r), flush=True)


rng = np.random.default_rng(0)
NMAX = 100_000
x, y = make_data(NMAX, rng)
q, yq = make_data(1000, np.random.default_rng(1))
m = E(x[:0], y[:0], weighting=True, work_dir=tempfile.mkdtemp(dir=scratch))
lo, add_total = 0, 0.0
for hi in (1000, 3000, 10000, 30000, 100000):
    lat = []
    for s in range(lo, hi, 500):
        t1 = time.perf_counter()
        m.add(x[s : s + 500], y[s : s + 500])
        m.ensure_index_sync()
        lat.append(time.perf_counter() - t1)
    add_total += sum(lat)
    evaluate(m, x, q, yq, "stream", hi, add_s=add_total, lat=lat)
    lo = hi

for n in (20_000, 100_000):
    r2 = np.random.default_rng(n + 8)
    x = r2.random((n, 8))
    y = np.sin(6 * x[:, :1])
    q = r2.random((1000, 8))
    yq = np.sin(6 * q[:, :1]) + 0.0
    t0 = time.perf_counter()
    m = E(x, y, weighting=True, work_dir=tempfile.mkdtemp(dir=scratch))
    m.ensure_index_sync()
    evaluate(m, x, q, yq, "oneshot", n, add_s=time.perf_counter() - t0)
    t0 = time.perf_counter()
    m = E(x[:0], y[:0], weighting=True, work_dir=tempfile.mkdtemp(dir=scratch))
    m.add(x, y)
    m.ensure_index_sync()
    evaluate(m, x, q, yq, "one_add", n, add_s=time.perf_counter() - t0)

with open(f"{tag}.json", "w") as fh:
    json.dump(out, fh, indent=1)
