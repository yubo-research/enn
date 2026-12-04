import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report_common import rows_by_n

HERE = Path(__file__).parent
NS = [10**5, 10**6, 3 * 10**6, 10**7, 3 * 10**7, 10**8]


def load(name):
    return rows_by_n(HERE / name)


def nlabel(n):
    e = len(str(n)) - 1
    return f"$10^{e}$" if str(n)[0] == "1" else f"$3{{\\cdot}}10^{e}$"


for pat in ("uniform", "optimizer"):
    a, b = load(f"r13_{pat}.jsonl"), load(f"final_{pat}.jsonl")
    print(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{pat}}}}}\\\\")
    for n in NS:
        ra, rb = a[n], b[n]
        cells = [
            nlabel(n),
            f"{ra['add_cum_s'] / n * 1e6:.2f}",
            f"{rb['add_cum_s'] / n * 1e6:.2f}",
            f"{ra['add_per_row_write_bytes']:.0f}",
            f"{rb['add_per_row_write_bytes']:.0f}",
            f"{ra['post_per_point_dev_read_ios']:.2f}",
            f"\\textbf{{{rb['post_per_point_dev_read_ios']:.2f}}}",
            f"{ra['post_per_point_read_bytes'] / 1024:.1f}",
            f"{rb['post_per_point_read_bytes'] / 1024:.1f}",
            f"{ra['post_s'] * 1e3:.1f}",
            f"{rb['post_s'] * 1e3:.1f}",
            f".{round(rb['nrmse'] * 1000):03d}"
            + ("" if ra["nrmse"] == rb["nrmse"] else "*"),
        ]
        print(" & ".join(cells) + "\\\\")
