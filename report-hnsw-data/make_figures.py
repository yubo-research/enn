from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
STORES = {"lsm": ("#eb6834", "D"), "flat": ("#2a78d6", "s"), "hnsw": ("#4a3aa7", "o")}
WIDTHS = {"lsm": 3.2, "flat": 2.0, "hnsw": 0.9}
TABLE_ORDER = ("hnsw", "flat", "lsm")
LINES = {"uniform": "-", "optimizer": "--"}
DIMS = (10, 100, 1000)
SEEDS = (0, 1, 2)
MIN_N = 100
INK, GRID = "#444444", "#e4e4e4"
POST = ("post_s", 1e3, "1,000 predictions (ms)")
POST_WARM = ("post_warm_s", 1e3, POST[2])
ADD = ("add_store_amort_s", 1e6, "add a row, without\nmetric fitting (µs)")
NRMSE = ("nrmse", 1.0, "NRMSE")
LOGLIK = ("loglik", 1.0, "log-likelihood / point")
STYLE = {
    "font.size": 7.5,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
}


def read_rows(folder, store, pattern, dim, seed, learn):
    path = HERE / folder / f"{store}_{pattern}_d{dim}_s{seed}_{learn}.jsonl"
    found = (json.loads(line) for line in path.read_text().splitlines())
    return {int(r["n"]): r for r in found if r["n"] >= MIN_N}


def series(key, seeds, store, pattern, dim, folder="rows", learn="weighting"):
    runs = [read_rows(folder, store, pattern, dim, s, learn) for s in seeds]
    ns = sorted(set.intersection(*(set(run) for run in runs)))
    return ns, np.array([[run[n][key] for n in ns] for run in runs])


def plot_quantity(ax, dim, quantity, seeds, folder="rows", nested=False):
    key, scale, _ = quantity
    for store, (color, marker) in STORES.items():
        for pattern, line in LINES.items():
            ns, v = series(key, seeds, store, pattern, dim, folder)
            v = v * scale
            lw = WIDTHS[store] if nested else 1.4
            ax.plot(ns, v.mean(0), line, marker=marker, ms=2 + lw, lw=lw, color=color)
            if len(seeds) > 1:
                ax.vlines(ns, v.min(0), v.max(0), color=color, lw=lw, alpha=0.4)
    ax.set_xscale("log")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if quantity is not LOGLIK:
        ax.set_ylim(bottom=0)


def legend(fig, ncol):
    handles = [
        Line2D([], [], color=c, ls=ls, marker=m, ms=3.4, lw=1.4, label=f"{s}, {p}")
        for s, (c, m) in STORES.items()
        for p, ls in LINES.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=ncol,
        frameon=False,
        columnspacing=1.0,
        handlelength=2.2,
    )


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200)


def grid_figure(name, quantities, better, nested=False):
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 3.7), sharex="col")
    for (quantity, seeds), line, direction in zip(
        quantities, axes, better, strict=True
    ):
        line[0].set_ylabel(f"{quantity[2]}\n({direction} is better)")
        for ax, dim in zip(line, DIMS, strict=True):
            plot_quantity(ax, dim, quantity, seeds, nested=nested)
    for top, bottom, dim in zip(axes[0], axes[1], DIMS, strict=True):
        top.set_title(f"D = {dim:,}", fontsize=8)
        bottom.set_xlabel("N (rows stored, log scale)")
    legend(fig, 6)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2)
    save(fig, name)


LARGE_YLIM_MS = 160


def large_figure():
    fig, axes = plt.subplots(1, 2, figsize=(3.55, 2.25))
    axes[0].set_ylabel(f"{POST[2]}\n(lower is better)")
    for ax, dim in zip(axes, DIMS, strict=False):
        plot_quantity(ax, dim, POST, (0,), "rows_large")
        ax.set_ylim(0, LARGE_YLIM_MS)
        ax.set_xlim(left=1e4 / 2)
        ax.set_title(f"D = {dim:,}", fontsize=8)
        ax.set_xlabel("N (log scale)")
    legend(fig, 3)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=0.8)
    save(fig, "fig_large")


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def short(v):
    return f"{float(format(v, '.2g')):,.0f}" if v >= 10 else f"{v:.1f}"


def at_largest_n(quantity, seeds, form, stores, pattern, dim):
    for store in stores:
        _, v = series(quantity[0], seeds, store, pattern, dim)
        yield form(v[:, -1].mean() * quantity[1])


def results_table():
    columns = (
        (POST, (0,), short, TABLE_ORDER),
        (POST_WARM, (0,), short, ("lsm",)),
        (ADD, SEEDS, short, TABLE_ORDER),
        (NRMSE, SEEDS, "{:.3f}".format, TABLE_ORDER),
    )
    lines = []
    for dim in DIMS:
        for pattern in LINES:
            n = max(read_rows("rows", "hnsw", pattern, dim, 0, "weighting"))
            cells = [
                c for column in columns for c in at_largest_n(*column, pattern, dim)
            ]
            lines.append(tex_row([f"{dim:,}", f"{n:,}", pattern, *cells]))
    return lines


def neighbors_table():
    text = (HERE / "recall.jsonl").read_text()
    found = [json.loads(line) for line in text.splitlines()]
    lines = []
    for i in range(0, len(found), 3):
        flat, hnsw, lsm = found[i : i + 3]
        cells = [f"{flat['dim']:,}", flat["pattern"], flat["order"]]
        cells += [f"{r['recall']:.2f}" for r in (hnsw, lsm)]
        cells += [f"{r['nrmse']:.2f}" for r in (hnsw, flat, lsm)]
        lines.append(tex_row(cells))
    return lines


def probe_rows(name, **wanted):
    rows = [json.loads(line) for line in (HERE / name).read_text().splitlines()]
    return [r for r in rows if all(r[k] == v for k, v in wanted.items())]


def stale_table():
    built = ("learned", "before", "off_by_0.3", "off_by_1", "unscaled")
    rows = probe_rows("stale.jsonl", width=30)
    lines = []
    for case in dict.fromkeys(r["case"] for r in rows):
        by = {r["built"]: r["recall"] for r in rows if r["case"] == case}
        pattern, dim, _ = case.split("_")
        cells = [f"{int(dim[1:]):,}", pattern, *(f"{by[b]:.2f}" for b in built)]
        lines.append(tex_row(cells))
    return lines


def tune_table():
    lines = []
    for links in (10, 30):
        for build in (30, 100, 300):
            for width in (10, 30, 100):
                setting = {"links": links, "build_width": build, "width": width}
                rows = probe_rows("tune.jsonl", searched="learned", **setting)
                worst = max(r["nrmse"] - r["nrmse_exact"] for r in rows)
                recall = min(r["recall"] for r in rows)
                times = [
                    np.mean([r[k] for r in rows]) for k in ("query_us", "build_us")
                ]
                cells = [f"{recall:.2f}", f"{worst:.3f}", *map(short, times)]
                lines.append(tex_row([str(links), str(build), str(width), *cells]))
    return lines


def largest_gap(other):
    gaps = []
    for dim in DIMS:
        for pattern in LINES:
            ns, a = series("nrmse", SEEDS, "hnsw", pattern, dim)
            _, b = series("nrmse", SEEDS, other, pattern, dim)
            gaps.append(np.abs(a - b)[:, np.array(ns) >= 1000].max())
    return float(max(gaps))


def main():
    plt.rcParams.update(STYLE)
    grid_figure("fig_times", ((POST, (0,)), (ADD, SEEDS)), ("lower", "lower"))
    grid_figure(
        "fig_quality", ((NRMSE, SEEDS), (LOGLIK, SEEDS)), ("lower", "higher"), True
    )
    large_figure()
    tables = {
        "results": results_table,
        "neighbors": neighbors_table,
        "stale": stale_table,
        "tune": tune_table,
    }
    for name, make in tables.items():
        (HERE / f"tab_{name}.tex").write_text("\n".join(make()) + "\n")
    print({other: largest_gap(other) for other in ("flat", "lsm")})


if __name__ == "__main__":
    main()
