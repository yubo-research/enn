import json
import statistics as st

import numpy as np


def load(name):
    with open(f"rows/{name}.jsonl") as f:
        return [json.loads(line) for line in f]


def rescore():
    for b, v in zip(load("rescore-baseline"), load("rescore-no_rescore")):
        print(
            f"D={b['d']:4d} eps={b['eps']:<6} self d2>0 {b['self_nonzero']}->{v['self_nonzero']}/{v['self_queries']}"
            f"  over-tol {b['items_err_over_tol']}->{v['items_err_over_tol']}  max rel err {v['max_rel_err']:.1e}"
            f"  tie recall {b['tie_recall']:.3f}->{v['tie_recall']:.3f}  warm {v['warm_ms_per_q'] / b['warm_ms_per_q']:.2f}x"
        )


def io(variant):
    caps = ["100000000", "200000000", "none"]
    pairs = [
        (x, y)
        for c in caps
        for x, y in zip(load(f"io-baseline-{c}"), load(f"io-{variant}-{c}"))
    ]
    for m in ["warm_ms_per_q", "cold_ms_per_q", "read_bytes_per_q", "leaf_reads_per_q"]:
        r = [y[m] / x[m] for x, y in pairs if x["test"] == "dedup" and x[m]]
        print(
            f"{variant} {m}: cells {len(r)} slower/more {sum(q > 1 for q in r)} median {st.median(r):.2f}"
            f" range {min(r):.2f}-{max(r):.2f}"
        )
    for x, y in pairs:
        if x["test"] == "stream":
            print(
                f"{variant} stream cap={x['cap']} N={x['n']:.0e} B={x['b']}: time {y['ms_per_q'] / x['ms_per_q']:.2f}x"
                f" bytes {y['read_bytes_per_q'] / x['read_bytes_per_q']:.2f}x"
            )


def enn():
    with open("enn_tie/baseline.json") as fb, open("enn_tie/no_rescore.json") as fv:
        b, v = json.load(fb), json.load(fv)
    for x, y in zip(b, v):
        mb, mv, t = np.array(x["mean"]), np.array(y["mean"]), np.array(x["y"])
        rb, rv = np.sqrt(((mb - t) ** 2).mean()), np.sqrt(((mv - t) ** 2).mean())
        se = np.max(np.array(y["se"]) / np.array(x["se"]))
        print(
            f"ENN D={x['d']} eps={x['eps']} ale={x['ale']} {x['q']}: rmse {rb:.3g}->{rv:.3g} max se ratio {se:.2f}"
        )


rescore()
io("no_dedup")
io("no_index_cache")
enn()
