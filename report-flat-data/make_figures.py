from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DIMS = (10, 100, 1000)
PATTERNS = ("uniform", "optimizer")
STORES = {"lsm": "#eb6834", "flat": "#2a78d6"}
WIDTHS = {"lsm": 2.6, "flat": 1.0}
SIZES = {"lsm": 5.0, "flat": 2.6}
STYLE = {"uniform": ("o", "-"), "optimizer": ("s", "--")}
SEEDS = (0, 1, 2)
TIMES = (
    ("post_s", 1e3, "posterior\n(ms / 1,000 points)", (0,)),
    ("add_store_amort_s", 1e6, "add, without metric\nlearning (µs / row)", SEEDS),
)
QUALITY = (
    ("nrmse", 1.0, "NRMSE\n(lower is better)", SEEDS),
    ("loglik", 1.0, "log-likelihood / point\n(higher is better)", SEEDS),
)
MIN_N = 100
INK, GRID = "#444444", "#e4e4e4"

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
)


def load(store, pattern, dim, seed, learn="weighting"):
    path = HERE / "rows" / f"{store}_{pattern}_d{dim}_s{seed}_{learn}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {int(r["n"]): r for r in rows if r["n"] >= MIN_N}


def values(store, pattern, dim, key, seeds, learn="weighting"):
    runs = [load(store, pattern, dim, s, learn) for s in seeds]
    ns = sorted(runs[0])
    return ns, np.array([[run[n][key] for n in ns] for run in runs])


def draw_line(ax, store, pattern, dim, quantity):
    key, scale, _, seeds = quantity
    ns, v = values(store, pattern, dim, key, seeds)
    v = v * scale
    marker, line = STYLE[pattern]
    color, width, size = STORES[store], WIDTHS[store], SIZES[store]
    ax.plot(ns, v.mean(0), line, marker=marker, ms=size, lw=width, color=color)
    if len(seeds) > 1:
        ax.vlines(ns, v.min(0), v.max(0), color=color, lw=width, alpha=0.4)


def draw_panel(ax, dim, quantity):
    for store in STORES:
        for pattern in PATTERNS:
            draw_line(ax, store, pattern, dim, quantity)
    ax.set_xscale("log")
    if quantity[0] != "loglik":
        ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def add_legend(fig):
    handles = [
        Line2D(
            [],
            [],
            color=STORES[s],
            ls=STYLE[p][1],
            marker=STYLE[p][0],
            ms=SIZES[s],
            lw=WIDTHS[s],
            label=f"{s}, {p}",
        )
        for s in STORES
        for p in PATTERNS
    ]
    fig.legend(
        handles=handles, loc="upper center", ncol=4, frameon=False, handlelength=3
    )


def figure(rows, name):
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.3, 3.5), sharex="col")
    for quantity, line in zip(rows, axes, strict=True):
        line[0].set_ylabel(quantity[2])
        for ax, dim in zip(line, DIMS, strict=True):
            draw_panel(ax, dim, quantity)
    for top, bottom, dim in zip(axes[0], axes[-1], DIMS, strict=True):
        top.set_title(f"D = {dim:,}", fontsize=8)
        bottom.set_xlabel("N (rows stored, log scale)")
    add_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200)


def summary_row(dim, pattern, store, learn):
    n = max(load(store, pattern, dim, 0, learn))

    def stat(key, how=np.mean, scale=1.0, seeds=SEEDS):
        v = [load(store, pattern, dim, s, learn)[n][key] for s in seeds]
        return float(how(v) * scale)

    return {
        "dim": dim,
        "n": n,
        "pattern": pattern,
        "store": store,
        "metric_learning": learn == "weighting",
        "post_ms": stat("post_s", scale=1e3, seeds=(0,)),
        "post_warm_ms": stat(
            "post_warm_s" if learn == "weighting" else "post_s", scale=1e3, seeds=(0,)
        ),
        "draw_ms": stat("draw_s", scale=1e3, seeds=(0,)),
        "add_us": stat("add_amort_s", scale=1e6),
        "add_store_us": stat("add_store_amort_s", scale=1e6),
        "nrmse": stat("nrmse"),
        "nrmse_min": stat("nrmse", np.min),
        "nrmse_max": stat("nrmse", np.max),
        "loglik": stat("loglik"),
        "peak_mib": stat("mem_peak_mib", np.max),
    }


def summary():
    return [
        summary_row(dim, pattern, store, learn)
        for learn in ("weighting", "no-weighting")
        for dim in DIMS
        for pattern in PATTERNS
        for store in STORES
    ]


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def pick(rows, dim, pattern, store, learn):
    want = (dim, pattern, store, learn)
    keys = ("dim", "pattern", "store", "metric_learning")
    return next(r for r in rows if tuple(r[k] for k in keys) == want)


def results_table(rows):
    lines = []
    for dim in DIMS:
        for pattern in PATTERNS:
            flat, lsm = (pick(rows, dim, pattern, s, True) for s in ("flat", "lsm"))
            lines.append(
                tex_row(
                    [
                        f"{dim:,}",
                        f"{flat['n']:,}",
                        pattern,
                        f"{flat['post_ms']:.0f}",
                        f"{lsm['post_ms']:.0f}",
                        f"{lsm['post_warm_ms']:.0f}",
                        f"{flat['add_store_us']:#.2g}".rstrip("."),
                        f"{float(format(lsm['add_store_us'], '.2g')):,.0f}",
                        f"{flat['nrmse']:.3f}",
                        f"{lsm['nrmse']:.3f}",
                    ]
                )
            )
    return lines


def neighbors_table():
    text = (HERE / "recall.jsonl").read_text()
    found = [json.loads(line) for line in text.splitlines()]
    lines = []
    for flat, lsm in zip(found[::2], found[1::2], strict=True):
        cells = [f"{flat['dim']:,}", flat["pattern"], flat["order"]]
        cells += [f"{r['recall']:.2f}" for r in (flat, lsm)]
        cells += [f"{r['nrmse']:.2f}" for r in (flat, lsm)]
        lines.append(tex_row(cells))
    return lines


def write_table(name, lines):
    (HERE / f"{name}.tex").write_text("\n".join(lines) + "\n")


def main():
    figure(TIMES, "fig_times")
    figure(QUALITY, "fig_quality")
    rows = summary()
    (HERE / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    write_table("tab_results", results_table(rows))
    write_table("tab_neighbors", neighbors_table())
    for r in rows:
        print(*(f"{v:.4g}" if isinstance(v, float) else v for v in r.values()))


if __name__ == "__main__":
    main()
