import json

import numpy as np
from finite import DIM, K
from sim import leaf_box, leaf_capacity, make_runs, neighbours_local, visited_leaves


def summarize(samples):
    return {
        "mean": samples.mean(axis=0).tolist(),
        "se": (samples.std(axis=0, ddof=1) / np.sqrt(len(samples))).tolist(),
    }


def direct(n, nq=3000):
    rng = np.random.default_rng(1)
    runs, _, small = make_runs(n, DIM)
    ends = np.cumsum([run.n for run in runs])
    hits = np.zeros((nq, 2))
    for i in range(nq):
        q = rng.random(DIM)
        x = rng.random((n, DIM))
        diff = x - q
        ids = np.argpartition(np.einsum("ij,ij->i", diff, diff), K - 1)[:K]
        boxes = visited_leaves(runs, q, 3, small)
        for idx in ids:
            j = np.searchsorted(ends, idx, side="right")
            if j == len(runs):
                hits[i] += 1
                continue
            lo, hi = leaf_box(runs[j], q)
            hits[i, 1] += ((lo <= x[idx]) & (x[idx] < hi)).all()
            hits[i, 0] += any(((a <= x[idx]) & (x[idx] < b)).all() for a, b in boxes[j])
    return dict(n=n, nq=nq, **summarize(hits / K))


def phase(nq=10000):
    rng = np.random.default_rng(2)
    d = 10
    residues = np.arange(d) * 3 % d
    widths = np.exp2(residues[:, None] / d - (np.arange(d) < residues[:, None]))
    np.testing.assert_allclose(widths.prod(axis=1), 1)
    samples = []
    for _ in range(nq):
        delta = neighbours_local(np.zeros(d), leaf_capacity(d), K, rng)
        factors = (1 - np.abs(delta) / widths[:, None, :]).clip(min=0)
        samples.append(factors.prod(axis=2).mean(axis=1))
    values = np.array(samples)
    return dict(
        residues=residues.tolist(),
        nq=nq,
        **summarize(values),
        paired_drop=summarize(values[:, 0] - values[:, 1]),
    )


if __name__ == "__main__":
    print(json.dumps(phase()), flush=True)
    for size in (1000, 10000):
        print(json.dumps(direct(size)), flush=True)
