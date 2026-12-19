import json

import numpy as np
from sim import leaf_box, make_runs, neighbours_local


def home_offsets(runs, q, nb):
    rows = []
    for r in runs:
        lo, hi = leaf_box(r, q)
        rows.append(np.abs(nb - q) / (hi - lo))
    return np.array(rows)


def lemma_home(n, d, k=10, nq=400, seed=0):
    rng = np.random.default_rng(seed)
    runs, l0, _ = make_runs(int(n), d)
    f = np.array([r.n for r in runs], float)
    f0 = l0 / (f.sum() + l0)
    f = f / (f.sum() + l0)
    lem, expo, xs = [], [], []
    for _ in range(nq):
        q = 0.25 + 0.5 * rng.random(d)
        nb = neighbours_local(q, int(n), k, rng)
        a_all = home_offsets(runs, q, nb)
        lem.append(
            f0 + (f[:, None] * np.clip(1 - a_all, 0, None).prod(2)).sum(0).mean()
        )
        expo.append(f0 + (f[:, None] * np.exp(-a_all.sum(2))).sum(0).mean())
        xs.append(a_all[0].sum(1).mean())
    return {
        "d": d,
        "n": n,
        "lemma": float(np.mean(lem)),
        "exp_approx": float(np.mean(expo)),
        "x_largest": float(np.mean(xs)),
        "f_largest": float(f[0]),
    }


if __name__ == "__main__":
    for d, n in [(3, 1e10), (10, 1e13), (10, 1e15), (30, 1e45)]:
        print(json.dumps(lemma_home(n, d)), flush=True)
