import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report_common import shared_legend

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e0"
plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 3.5,
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "none",
        "legend.fontsize": 6.5,
    }
)
NMIN = 1e5


def load(name):
    path = HERE / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def big(rows):
    return [r for r in rows if r["n"] >= NMIN]


def ln_fit(ns, ys):
    a = np.vstack([np.ones(len(ns)), np.log(ns)]).T
    coef, *_ = np.linalg.lstsq(a, np.asarray(ys), rcond=None)
    return coef


def overlay(ax, ns, ys, color):
    c = ln_fit(ns, ys)
    xs = np.logspace(math.log10(min(ns)), math.log10(max(ns)), 50)
    ax.plot(xs, c[0] + c[1] * np.log(xs), ":", color=color, lw=1.0)


def series(ax, rows, fn, *, color, label, style="-", marker="o", fit=True):
    rows = big(rows)
    if not rows:
        return
    ns = [r["n"] for r in rows]
    ys = [fn(r) for r in rows]
    ax.plot(ns, ys, linestyle=style, color=color, marker=marker, label=label)
    if fit and len(ns) > 2:
        overlay(ax, ns, ys, color)


def cum_us(r):
    return r["add_cum_s"] / r["n"] * 1e6


def logx(ax, ylabel, title):
    ax.set_xscale("log")
    ax.set_xlabel("rows N")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=7.5, loc="left", color=INK)


UNI_BASE, UNI_FULL, UNI_FINAL = (
    "base_uniform.jsonl",
    "fullleaf_uniform.jsonl",
    "final_uniform.jsonl",
)
OPT_BASE, OPT_FINAL, UNI_1E9 = (
    "base_optimizer_r11.jsonl",
    "final_optimizer.jsonl",
    "final_uniform_1e9_ebs.jsonl",
)
PROBE_N = 30_000_000


ALL_SERIES = ("full", "optimizer")


def compare(ax, fn, *, fit=True, extra=ALL_SERIES):
    series(ax, load(UNI_BASE), fn, color=BLUE, label="report 11, uniform", fit=fit)
    if "full" in extra:
        series(
            ax, load(UNI_FULL), fn, color=AQUA, label="full leaves, uniform", fit=fit
        )
    series(ax, load(UNI_FINAL), fn, color=ORANGE, label="final, uniform", fit=fit)
    if "optimizer" in extra:
        series(
            ax,
            load(OPT_BASE),
            fn,
            color=BLUE,
            label="report 11, optimizer",
            style="--",
            marker="s",
            fit=False,
        )
        series(
            ax,
            load(OPT_FINAL),
            fn,
            color=ORANGE,
            label="final, optimizer",
            style="--",
            marker="s",
            fit=False,
        )
    series(
        ax,
        load(UNI_1E9),
        fn,
        color=ORANGE,
        label="final, uniform, EBS volume (to $10^9$)",
        style="None",
        marker="x",
        fit=False,
    )


def panel_add_time(ax):
    compare(ax, cum_us)
    logx(ax, "cumulative add time / N (µs)", "(a) Amortized add time")
    ax.set_ylim(bottom=0)


def panel_bytes(ax):
    compare(ax, lambda r: r["add_per_row_write_bytes"], extra=("full",))
    logx(ax, "device bytes written / row", "(b) Bytes written per added row (uniform)")
    ax.set_ylim(bottom=0)


def probe_value(name, key):
    rows = [r for r in load(name) if r["n"] == PROBE_N]
    return rows[0][key] if rows else float("nan")


def panel_breakdown(ax):
    probes = [
        ("report-11\ncode", "probe_p_base2.jsonl"),
        ("full\nleaves", "probe_p_full.jsonl"),
        ("final", "probe_p_mem.jsonl"),
    ]
    parts = [
        ("user_s", "user CPU", BLUE),
        ("sys_s", "system CPU", AQUA),
        ("io_stall_s", "I/O stall", ORANGE),
    ]
    x = np.arange(len(probes))
    width = 0.24
    for k, (key, label, color) in enumerate(parts):
        vals = [probe_value(f, key) for _, f in probes]
        ax.bar(x + (k - 1) * (width + 0.02), vals, width, color=color, label=label)
    walls = [probe_value(f, "row_us") for _, f in probes]
    ax.plot(x, walls, "_", color=INK, markersize=14, mew=1.5, label="wall time")
    ax.set_xticks(x, [p[0] for p in probes])
    ax.set_ylabel("µs per added row, $10^7\\to3\\cdot10^7$")
    ax.set_title(
        "(c) Where add time goes (uniform)", fontsize=7.5, loc="left", color=INK
    )
    ax.set_ylim(0, 11)
    ax.legend(loc="upper right", ncol=2)


def save(fig, stem):
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.84))
    fig.savefig(HERE / f"{stem}.pdf")
    fig.savefig(HERE / f"{stem}.png", dpi=200)


def fig_adds():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    panel_add_time(axes[0])
    panel_bytes(axes[1])
    panel_breakdown(axes[2])
    shared_legend(fig, axes[0])
    save(fig, "fig_adds")


def percall(name):
    rows = [r for r in load(name) if r.get("batch") == 16]
    out = {}
    for r in rows:
        out.setdefault(r["n"], []).append(r["ios"])
    return sorted((n, statistics.median(v)) for n, v in out.items())


def panel_reads(ax):
    compare(ax, lambda r: r["post_per_point_dev_read_ios"], extra=("optimizer",))
    ax.set_ylim(0, 2.3)
    logx(ax, "cold device reads per query point", "(a) Batches of 1,000 queries")
    ax.set_ylim(bottom=0)


def panel_unshared(ax):
    for name, color, label in (
        ("percall_r11.jsonl", BLUE, "report 11"),
        ("percall_final.jsonl", ORANGE, "final"),
    ):
        pts = [(n, v) for n, v in percall(name) if n >= NMIN]
        if pts:
            ns, vs = zip(*pts)
            ax.plot(ns, vs, "-", color=color, marker="o", label=label)
            if len(ns) > 2:
                overlay(ax, ns, vs, color)
    logx(ax, "cold device reads per query", "(b) Unshared: batches of 16")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")


def panel_nrmse(ax):
    compare(ax, lambda r: r["nrmse"], fit=False, extra=("optimizer",))
    logx(ax, "NRMSE of the posterior mean", "(c) Prediction error")
    ax.set_ylim(bottom=0)


def fig_queries():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    panel_reads(axes[0])
    panel_unshared(axes[1])
    panel_nrmse(axes[2])
    shared_legend(fig, axes[0])
    save(fig, "fig_queries")


if __name__ == "__main__":
    fig_adds()
    fig_queries()
