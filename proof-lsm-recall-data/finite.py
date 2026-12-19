import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, factorial, roots_genlaguerre
from sim import make_runs, visited_leaves

K = 10
DIM = 100
SIZES = (
    1000,
    3000,
    10000,
    30000,
    100000,
    300000,
    1000000,
    3000000,
    10000000,
    30000000,
    100000000,
)


def beta_rule(n, order):
    t, weights = roots_genlaguerre(order, K - 1)
    scale = np.prod(1 - np.arange(1, K + 1) / n) / factorial(K - 1)
    return t / n, weights * scale * np.exp(t + (n - K - 1) * np.log1p(-t / n))


class BallVolumes:
    def __init__(self, q, period, cutoff):
        self.q = q
        self.s = (
            0.8
            + 2j * np.pi * np.arange(int(period * cutoff / (2 * np.pi)) + 1) / period
        )
        self.root = np.sqrt(self.s)
        self.left = erf(-q[:, None] * self.root)
        self.right = erf((1 - q[:, None]) * self.root)
        self.width = self.right - self.left
        self.cube = (self.width * (np.sqrt(np.pi) / (2 * self.root))).prod(axis=0)
        self.cube *= 2 / (period * self.s)
        self.cube[0] *= 0.5

    def box(self, lo, hi):
        idx = np.flatnonzero((lo > 0) | (hi < 1))
        left = self.left[idx].copy()
        right = self.right[idx].copy()
        for end, default, values in ((lo, 0, left), (hi, 1, right)):
            mask = end[idx] != default
            dims = idx[mask]
            values[mask] = erf((end[dims] - self.q[dims])[:, None] * self.root)
        return self.cube * ((right - left) / self.width[idx]).prod(axis=0)

    def kernel(self, n, order):
        def inverse(p):
            return brentq(lambda x: (np.exp(x * self.s) @ self.cube).real - p, 0, 30)

        probs, weights = beta_rule(n, order)
        radii_sq = np.array([inverse(p) for p in probs])
        kernel = weights @ np.exp(radii_sq[:, None] * self.s) * (n / K)
        if abs((kernel @ self.cube).real - 1) > 1e-7:
            raise ArithmeticError("Whole-cube recall must equal one")
        return kernel


def conditional(volumes, n, order):
    runs, l0, small = make_runs(n, DIM)
    boxes = visited_leaves(runs, volumes.q, 3, small)
    kernel = volumes.kernel(n, order)
    full = home = l0 / n
    for j, run in enumerate(runs):
        for i, (lo, hi) in enumerate(boxes[j]):
            mass = (kernel @ volumes.box(lo, hi)).real * run.n / n
            full += mass
            if i == 0:
                home += mass
    if not 0 <= home <= full <= 1 + 1e-7:
        raise ArithmeticError((home, full))
    return full, home


def sweep(nq, sizes=SIZES):
    rng = np.random.default_rng(0)
    samples = []
    differences = []
    for i in range(nq):
        q = rng.random(DIM)
        base = BallVolumes(q, 50, 12)
        values = np.array([conditional(base, n, 24) for n in sizes])
        samples.append(values)
        if i < 10:
            fine = BallVolumes(q, 75, 18)
            check = np.array([conditional(fine, n, 48) for n in sizes])
            differences.append(abs(check - values))
    means = np.mean(samples, axis=0)
    errors = np.std(samples, axis=0, ddof=1) / np.sqrt(nq)
    for n, (full, home), (se, home_se), diff in zip(
        sizes, means, errors, np.max(differences, axis=0)
    ):
        print(
            json.dumps(
                {
                    "n": n,
                    "nq": nq,
                    "recall": full,
                    "home": home,
                    "se": se,
                    "home_se": home_se,
                    "max_refinement_change": max(diff),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    sweep(1000)
