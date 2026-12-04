import json
from pathlib import Path

HERE = Path(__file__).parent


def load(name):
    return {
        int(r["n"]): r for r in map(json.loads, (HERE / name).read_text().splitlines())
    }


for tag, name in (
    ("r13", "r13_uniform_1e9_ebs.jsonl"),
    ("blk6", "final_uniform_1e9_ebs.jsonl"),
):
    d = load(name)
    first = True
    for n in (10**8, 3 * 10**8, 10**9):
        if n not in d:
            continue
        r = d[n]
        w, rd = r["add_per_row_write_bytes"], r["add_per_row_read_bytes"]
        mbs = (w + rd) / r["add_row_s"] / 1e6
        e = len(str(n)) - 1
        nl = f"$10^{e}$" if str(n)[0] == "1" else f"$3{{\\cdot}}10^{e}$"
        cells = [
            tag if first else "",
            nl,
            f"{r['add_cum_s'] / n * 1e6:.2f}",
            f"{r['add_row_s'] * 1e6:.2f}",
            f"{w:.0f}",
            f"{rd:.0f}",
            f"{mbs:.0f}",
            f"{r['post_per_point_dev_read_ios']:.2f}",
            f"{r['post_per_point_read_bytes'] / 1024:.1f}",
            f".{round(r['nrmse'] * 1000):03d}",
            f"{r['mem_anon_mib']:.1f}",
        ]
        print(" & ".join(cells) + "\\\\")
        first = False
