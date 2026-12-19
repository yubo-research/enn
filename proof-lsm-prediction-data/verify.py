import io
import json
import subprocess
import sys
import tempfile
from bisect import bisect_left
from heapq import merge
from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import cdist


def morton(points):
    n, d = points.shape
    b = max(1, (64 + d - 1) // d)
    words = np.asarray(points * 2**b, dtype=">u4")
    bits = np.unpackbits(words.view(np.uint8).reshape(n, d, 4), axis=2)
    packed = np.packbits(bits[:, :, -b:].transpose(0, 2, 1).reshape(n, -1), axis=1)
    keys = [int.from_bytes(row, "big") for row in packed]
    assert len(set(keys)) == n
    return keys, packed.shape[1] * 8


def cascade(keys):
    levels = []
    end = len(keys)
    unit = 1
    while end:
        start = end - (end // unit % 8) * unit
        levels.append(sorted((keys[i], i) for i in range(start, end)))
        end = start
        unit *= 8
    aug = []
    below = []
    for rows in reversed(levels):
        catalog = list(merge(rows, below[15::16]))
        gaps = [(0, 0)]
        i = j = 0
        for x in catalog:
            while i < len(rows) and rows[i] <= x:
                i += 1
            while j < len(below) and below[j] <= x:
                j += 1
            gaps.append((i, j))
        aug.append((rows, catalog, gaps))
        below = catalog
    return aug[::-1]


def ranks(index, key):
    start = 0
    for rows, catalog, gaps in index:
        pos = start
        while pos < len(catalog) and catalog[pos] < key:
            pos += 1
        assert pos - start <= 15
        rank, start = gaps[pos]
        assert rank == bisect_left(rows, key)
        yield rows, rank


def check_gaps():
    rng = np.random.default_rng(42)
    for n in [1, 7, 8, 63, 64, 65, 511, 512, 513, 4095, 4096, 4097]:
        a = rng.integers(0, 30, n)
        for q in range(-1, 32):
            list(ranks(cascade(a), (q, -1)))


def search(probe, x, y, q, k):
    with tempfile.TemporaryDirectory() as path:
        blob = b"".join(v.astype("<f8").tobytes() for v in [x, y, q])
        args = [probe, *map(str, [*x.shape, len(q), k])]
        raw = subprocess.check_output(args, cwd=path, input=blob)
    pairs = np.loadtxt(io.BytesIO(raw)).reshape(len(q), k, 2)
    return pairs[:, :, 0].astype(int), pairs[:, :, 1]


def posterior(ids, scores, y):
    w = 1 / (1e-9 + 0.1 + scores)
    z = 0.01 + sum(w)
    p = w / z
    prior = 0.01 / z
    return p @ y[ids] + prior * y.mean(), p, prior


class Context(NamedTuple):
    n: int
    d: int
    seed: int
    k: int
    x: np.ndarray
    y: np.ndarray
    keys: list
    width: int
    index: list
    key_array: np.ndarray
    prior: float


class Reference(NamedTuple):
    exact: np.ndarray
    mu: float
    weights: np.ndarray
    p0: float
    truth: float
    dist: np.ndarray


def window_configs(ctx, i, dist, live, reported):
    windows = list(ranks(ctx.index, (ctx.keys[ctx.n + i], -1)))
    configs = [("rust", live, reported)]
    for w in [ctx.k, 100]:
        pool = [j for rows, r in windows for _, j in rows[max(0, r - w) : r + w]]
        ids = np.array(pool)[np.argsort(dist[pool])[: ctx.k]]
        configs.append((f"w{w}", ids, dist[ids]))
    return configs


def smallest_prefix_diameter2(ctx, i):
    xor = ctx.key_array ^ ctx.keys[ctx.n + i]
    h = ctx.width - int(np.partition(xor, ctx.k - 1)[ctx.k - 1]).bit_length()
    a, b = divmod(h, ctx.d)
    return (ctx.d - 0.75 * b) * 4.0 ** (-a)


def score_config(ctx, ref, ids, scores):
    dist = ref.dist
    assert len(set(ids)) == ctx.k and min(ids) >= 0
    mu, p, t = posterior(ids, scores, ctx.y)
    r = np.sqrt(dist[ids].max())
    delta = dict(zip(ids, p))
    for j, weight in zip(ref.exact, ref.weights):
        delta[j] = delta.get(j, 0) - weight
    gap = abs(ctx.prior - ref.truth)
    bound = sum(abs(c) * np.sqrt(dist[j]) for j, c in delta.items())
    bound += abs(t - ref.p0) * gap
    absolute = p @ np.sqrt(dist[ids]) + t * gap
    assert abs(mu - ref.mu) <= bound + 1e-12
    assert abs(mu - ref.truth) <= absolute + 1e-12
    return {
        "radius": r,
        "ratio": r / np.sqrt(max(dist[ref.exact])),
        "recall": len(set(ref.exact) & set(ids)) / ctx.k,
        "change": abs(mu - ref.mu),
        "bound": bound,
        "error": abs(mu - ref.truth),
        "absolute": absolute,
        "exact_error": abs(ref.mu - ref.truth),
    }


def query_rows(ctx, i, point, live, reported):
    truth = np.linalg.norm(point)
    dist = cdist(point[None], ctx.x, "sqeuclidean")[0]
    exact = np.argpartition(dist, ctx.k - 1)[: ctx.k]
    mu, weights, p0 = posterior(exact, dist[exact], ctx.y)
    ref = Reference(exact, mu, weights, p0, truth, dist)
    diameter2 = smallest_prefix_diameter2(ctx, i)
    for name, ids, scores in window_configs(ctx, i, dist, live, reported):
        row = score_config(ctx, ref, ids, scores)
        if name != "rust":
            assert row["radius"] ** 2 <= diameter2 + 1e-12
        head = {"n": ctx.n, "d": ctx.d, "seed": ctx.seed, "query": i, "method": name}
        yield {**head, **row}


def trial(probe, n, d, seed, k=10, count=300):
    rng = np.random.default_rng(seed)
    x = rng.random((n, d))
    q = rng.random((count, d))
    y = np.linalg.norm(x, axis=1)
    live, reported = search(probe, x, y, q, k)
    keys, width = morton(np.vstack([x, q]))
    key_array = np.array(keys[:n], dtype=object)
    ctx = Context(
        n, d, seed, k, x, y, keys, width, cascade(keys[:n]), key_array, y.mean()
    )
    for i, point in enumerate(q):
        yield from query_rows(ctx, i, point, live[i], reported[i])


SUMMARY_FIELDS = ["recall", "ratio", "change", "bound", "error", "exact_error"]


def summarize(d, n, data):
    for method in ["rust", "w10", "w100"]:
        rows = [r for r in data if r["method"] == method]
        cells = []
        for field in SUMMARY_FIELDS:
            v = np.array([r[field] for r in rows])
            cells.append(f"{v.mean():.5g}({v.std(ddof=1) / len(v) ** 0.5:.2g})")
        print(d, n, method, *cells, "", flush=True)


def measure(out, probe, d, n):
    data = list(trial(probe, n, d, seed=d + n))
    for row in data:
        print(json.dumps(row), file=out)
    summarize(d, n, data)


def main():
    check_gaps()
    with open("measurements.jsonl", "w") as out:
        for d in [2, 10, 100]:
            for n in [10000, 100000]:
                measure(out, sys.argv[1], d, n)


if __name__ == "__main__":
    main()
