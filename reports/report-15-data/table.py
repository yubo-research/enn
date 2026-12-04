import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report_common import rows_by_n

HERE = Path(__file__).parent


def rows(name):
    return rows_by_n(HERE / name)


def gross_w(r):
    return r["add_per_row_write_bytes"]


def fmt_n(n):
    e = len(str(n)) - 1
    return f"$10^{e}$" if str(n)[0] == "1" else f"$3{{\\cdot}}10^{e}$"


def main_table(old, new, label):
    a, b = rows(old), rows(new)
    print(f"\\multicolumn{{12}}{{@{{}}l}}{{\\emph{{{label}}}}}\\\\")
    for n in sorted(set(a) & set(b)):
        x, y = a[n], b[n]
        cells = [
            fmt_n(n),
            f"{x['add_cum_s'] / n * 1e6:.2f}",
            f"\\textbf{{{y['add_cum_s'] / n * 1e6:.2f}}}",
            f"{gross_w(x):.0f}",
            f"\\textbf{{{gross_w(y):.0f}}}",
            f"{x['add_per_row_read_bytes']:.0f}",
            f"\\textbf{{{y['add_per_row_read_bytes']:.0f}}}",
            f"{x['post_per_point_dev_read_ios']:.2f}",
            f"{y['post_per_point_dev_read_ios']:.2f}",
            f"{x['post_s'] * 1e3:.1f}",
            f"{y['post_s'] * 1e3:.1f}",
            f"{y['nrmse']:.3f}"
            if abs(x["nrmse"] - y["nrmse"]) < 1e-12
            else f"{x['nrmse']:.3f}/{y['nrmse']:.3f}",
        ]
        print(" & ".join(cells) + "\\\\")


if __name__ == "__main__":
    main_table(sys.argv[1], sys.argv[2], sys.argv[3])
