import functools
import heapq
import math

import numpy as np
from schedule import memory_run_rows, runs_scaled


def leaf_capacity(d, m=1):
    header = 4 + 16 * d if d <= 256 else 4 + 12 * d
    row = 4 + 2 * d + 8 * m
    need = header + 64 * row
    page = 4096
    size = -(-need // page) * page
    return (size - header) // row


def cell_rows(d, m=1):
    u = min(131_072, (16 << 20) // (12 + 8 * (d + m)))
    return min(16_384, u // 8)


def full_leaf_split(m, cap):
    leaves = math.ceil(m / cap - 1e-9)
    if leaves <= 2:
        return m / 2
    return (leaves // 2) * cap


class Run:
    def __init__(self, n, d, cap, ccell, disk):
        self.n, self.d, self.cap, self.ccell, self.disk = n, d, cap, ccell, disk

    def split(self, lo, hi, rows):
        if rows <= self.cap * (1 + 1e-9):
            return None
        w = hi - lo
        dim = int(np.argmax(w))
        if self.disk and rows > self.ccell:
            return dim, lo[dim] + 0.5 * w[dim], 0.5
        f = full_leaf_split(rows, self.cap) / rows
        return dim, lo[dim] + f * w[dim], f


def leaf_box(run, x):
    lo, hi, rows = np.zeros(run.d), np.ones(run.d), float(run.n)
    while (s := run.split(lo, hi, rows)) is not None:
        dim, v, f = s
        if x[dim] < v:
            hi = hi.copy()
            hi[dim] = v
            rows *= f
        else:
            lo = lo.copy()
            lo[dim] = v
            rows *= 1 - f
    return lo, hi


def descend(run, q, node, push):
    lb, lo, hi, rows = node
    while (s := run.split(lo, hi, rows)) is not None:
        dim, v, f = s
        gap = q[dim] - v
        flo, fhi = lo.copy(), hi.copy()
        if gap < 0:
            flo[dim] = v
            hi = hi.copy()
            hi[dim] = v
            frows, rows = rows * (1 - f), rows * f
        else:
            fhi[dim] = v
            lo = lo.copy()
            lo[dim] = v
            frows, rows = rows * f, rows * (1 - f)
        push(lb + gap * gap, flo, fhi, frows)
    return lo, hi


def visited_leaves(runs, q, extra, small_rows):
    large = [i for i, r in enumerate(runs) if r.n > small_rows]
    small = [i for i, r in enumerate(runs) if r.n <= small_rows]
    large_left = len(large) + extra if large else 0
    total = 2 * len(small) + large_left
    heap = [
        (0.0, i, 0, np.zeros(r.d), np.ones(r.d), float(r.n)) for i, r in enumerate(runs)
    ]
    heapq.heapify(heap)
    tick = [len(heap)]
    out = {i: [] for i in range(len(runs))}
    count = 0
    while heap and count < total:
        lb, i, _, lo, hi, rows = heapq.heappop(heap)
        run = runs[i]
        if run.n > small_rows and large_left == 0:
            continue

        def push(bound, flo, fhi, frows, i=i):
            tick[0] += 1
            heapq.heappush(heap, (bound, i, tick[0], flo, fhi, frows))

        out[i].append(descend(run, q, (lb, lo, hi, rows), push))
        count += 1
        if run.n > small_rows:
            large_left -= 1
    return out


@functools.cache
def make_runs(n, d, m=1):
    sizes, l0 = runs_scaled(n, d, m)
    cap, ccell, small = leaf_capacity(d, m), cell_rows(d, m), memory_run_rows(d, m)
    return [Run(s, d, cap, ccell, s > small) for s in sizes], l0, small


def nearest_in_box(q, lo, hi, cnt, k, rng):
    d = len(q)
    best_x, best_d = np.empty((0, d)), np.empty(0)
    for start in range(0, cnt, 100_000):
        m = min(100_000, cnt - start)
        x = lo + (hi - lo) * rng.random((m, d))
        dist = np.sqrt(((x - q) ** 2).sum(1))
        keep = np.argpartition(dist, min(k, m) - 1)[:k] if m > k else np.arange(m)
        best_x = np.vstack([best_x, x[keep]])
        best_d = np.concatenate([best_d, dist[keep]])
        if len(best_d) > k:
            idx = np.argpartition(best_d, k - 1)[:k]
            best_x, best_d = best_x[idx], best_d[idx]
    return best_x, best_d


def neighbours(q, n, k, rng, interior):
    d = len(q)
    rho = (k / n * math.gamma(d / 2 + 1) / math.pi ** (d / 2)) ** (1 / d) * 1.6
    while True:
        lo, hi = np.maximum(q - rho, 0), np.minimum(q + rho, 1)
        vol = float(np.prod(hi - lo))
        cnt = rng.poisson(n * vol)
        if cnt >= k:
            best_x, best_d = nearest_in_box(q, lo, hi, cnt, k, rng)
            covered = rho >= 1 or bool(np.all(hi - lo >= 1)) or best_d.max() <= rho
            if covered:
                return best_x
        rho *= 1.5


def neighbours_local(q, n, k, rng):
    d = len(q)
    vols = np.cumsum(rng.exponential(size=k)) / n
    r = (vols * math.gamma(d / 2 + 1) / math.pi ** (d / 2)) ** (1 / d)
    u = rng.standard_normal((k, d))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return q + r[:, None] * u


def recall(n, d, k=10, *, nq=200, extra=3, seed=0, interior=False, m=1, runs=None):
    rng = np.random.default_rng(seed)
    if runs is None:
        runs, l0, small_rows = make_runs(n, d, m)
    else:
        runs, l0, small_rows = runs
    if not runs:
        return 1.0, 0.0
    w = np.array([r.n for r in runs] + [l0], float)
    w /= w.sum()
    hits = []
    for _ in range(nq):
        q = rng.random(d)
        if interior:
            q = 0.25 + 0.5 * q
        nb = (
            neighbours_local(q, n, k, rng)
            if interior
            else neighbours(q, n, k, rng, interior)
        )
        owner = rng.choice(len(w), size=k, p=w)
        boxes = visited_leaves(runs, q, extra, small_rows)
        found = 0
        for x, j in zip(nb, owner):
            if j == len(runs):
                found += 1
                continue
            found += any(np.all(lo <= x) and np.all(x < hi) for lo, hi in boxes[j])
        hits.append(found / k)
    return float(np.mean(hits)), float(np.std(hits) / math.sqrt(nq))


if __name__ == "__main__":
    import sys

    d = int(sys.argv[1])
    for n in map(float, sys.argv[2:]):
        r3 = recall(int(n), d)
        r0 = recall(int(n), d, extra=0)
        print(
            f"D={d} N={n:.0e} recall={r3[0]:.3f}±{r3[1]:.3f} home_only={r0[0]:.3f}±{r0[1]:.3f}",
            flush=True,
        )
