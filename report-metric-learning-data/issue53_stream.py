import json
import sys
import tempfile

sys.path.insert(0, sys.argv[1])
import numpy as np

from enn import EpistemicNearestNeighbors as E
from enn import _rust


def run_seed(n, shuffle, seed):
    rng = np.random.default_rng(seed)
    x = np.c_[rng.random(n) - 0.5, (rng.random(n) >= 0.9).astype(float)]
    y = (0.3 * x[:, 0] + np.arange(n) / n + 0.1 * (rng.random(n) - 0.5)).reshape(-1, 1)
    if shuffle:
        p = rng.permutation(n)
        x, y = x[p], y[p]
    m = E(x[:0], y[:0], weighting=True, work_dir=tempfile.mkdtemp())
    for s in range(0, n, 50):
        m.add(x[s : s + 50], y[s : s + 50])
    snap = _rust.metric_snapshot(m._rust_model)
    w = np.asarray(snap.weights)
    if not snap.uses_learned_metric:
        return 0, 0
    return 1, int(w[1] > 0.01 * w[0])


def main():
    tag = sys.argv[2]
    for n in (1000, 5000):
        for shuffle in (False, True):
            runs = [run_seed(n, shuffle, seed) for seed in range(20)]
            kept, flag = sum(r[0] for r in runs), sum(r[1] for r in runs)
            print(
                tag,
                json.dumps(
                    {"n": n, "shuffled": shuffle, "kept": kept, "flag_weighted": flag}
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
