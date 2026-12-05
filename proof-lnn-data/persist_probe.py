import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(
    0,
    "/home/dsweet/.malvinconf/logs/e8b381f3042dca29/20261204_141645_2s2mj4rk/_run/trees/fin2/src",
)
import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors as ENN


def main():
    N, persist_each, wd = int(float(sys.argv[1])), sys.argv[2] == "1", sys.argv[3]
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(os.path.dirname(wd), exist_ok=True)
    rng = np.random.default_rng(0)
    d = 10
    X = rng.random((N + 1, d))
    Y = rng.random((N + 1, 1))
    m = ENN(X[:1], Y[:1], work_dir=wd, store="LNN", weighting=True)
    t0 = time.perf_counter()
    marks = {}
    for i in range(1, N + 1):
        m.add(X[i : i + 1], Y[i : i + 1])
        if persist_each:
            m.persist_index_to_disk()
        if i in (1000, 3000, 10000, 30000, 100000):
            marks[i] = time.perf_counter() - t0
    m.persist_index_to_disk()
    man = None
    for root, _, files in os.walk(wd):
        if "pages.bin" in files:
            man = json.loads(Path(root, "pages.bin").read_text())
    runs = [len(l) for l in man["levels"]]
    print(
        json.dumps(
            {
                "N": N,
                "persist_each_add": persist_each,
                "runs_per_level": runs,
                "total_runs": sum(runs),
                "add_s_total": time.perf_counter() - t0,
                "marks_s": marks,
            }
        )
    )


if __name__ == "__main__":
    main()
