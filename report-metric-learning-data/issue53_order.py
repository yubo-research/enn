import sys

sys.path.insert(0, sys.argv[1])
import numpy as np

from enn import _rust


def main():
    rng = np.random.default_rng(7)
    n = 1000
    x = np.c_[rng.random(n) - 0.5, (rng.random(n) >= 0.9).astype(float)]
    y = 0.3 * x[:, 0] + np.arange(n) / n + 0.1 * (rng.random(n) - 0.5)
    for name, p in [
        ("input", np.arange(n)),
        ("reversed", np.arange(n)[::-1]),
        ("shuffled", rng.permutation(n)),
    ]:
        s = np.asarray(_rust.sobol_index(x[p], y[p], None))
        print(
            sys.argv[2],
            name,
            "sobol dim0 {:.4f} flag {:.4f}".format(*tuple(np.ravel(s)[:2])),
        )


if __name__ == "__main__":
    main()
