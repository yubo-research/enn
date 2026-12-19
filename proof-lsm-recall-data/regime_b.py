import json
import sys

import numpy as np
from sim import leaf_box, make_runs, neighbours


def home_sample(big, n, d, rng):
    q = rng.random(d)
    nb = neighbours(q, int(n), 10, rng, False)
    lo, hi = leaf_box(big, q)
    ad = np.abs(nb - q)
    split = (hi - lo) < 1
    a = np.where(split, ad / (1 - ad), 0.0)
    return (
        ad.mean(),
        int(split.sum()),
        np.clip(1 - a, 0, None).prod(1).mean(),
        np.mean([np.all((lo <= x) & (x < hi)) for x in nb]),
    )


def regime_row(n, d=100, nq=40):
    rng = np.random.default_rng(0)
    runs, _, _ = make_runs(int(n), d)
    big = runs[0]
    deltas, hs, lem, hit = zip(*(home_sample(big, n, d, rng) for _ in range(nq)))
    dl, h = float(np.mean(deltas)), float(np.mean(hs))
    return {
        "n": n,
        "f_largest": big.n / n,
        "delta": dl,
        "h": h,
        "lemma": float(np.mean(lem)),
        "approx": (1 - dl / (1 - dl)) ** h,
        "simulated_hit": float(np.mean(hit)),
    }


if __name__ == "__main__":
    for n in map(float, sys.argv[1:]):
        print(json.dumps(regime_row(n)), flush=True)
