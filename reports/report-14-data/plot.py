import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report_common import jsonl_rows, plot_rows, shared_legend

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#c9a227"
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
PROBE_N = 30_000_000


def rows_of(name):
    return jsonl_rows(HERE / name)


def series(ax, name, fn, **style):
    plot_rows(ax, [r for r in rows_of(name) if r["n"] >= NMIN], fn, **style)


def compare(ax, fn, *, optimizer=True, ebs=True):
    series(ax, "r13_uniform.jsonl", fn, color=BLUE, label="report 13, uniform")
    series(ax, "final_uniform.jsonl", fn, color=ORANGE, label="this report, uniform")
    if optimizer:
        series(
            ax,
            "r13_optimizer.jsonl",
            fn,
            color=BLUE,
            label="report 13, optimizer",
            style="--",
            marker="s",
        )
        series(
            ax,
            "final_optimizer.jsonl",
            fn,
            color=ORANGE,
            label="this report, optimizer",
            style="--",
            marker="s",
        )
    if ebs:
        series(
            ax,
            "r13_uniform_1e9_ebs.jsonl",
            fn,
            color=BLUE,
            label="report 13, uniform, EBS",
            style=":",
            marker="x",
        )
        series(
            ax,
            "final_uniform_1e9_ebs.jsonl",
            fn,
            color=ORANGE,
            label="this report, uniform, EBS",
            style=":",
            marker="x",
        )


def logx(ax, ylabel, title):
    ax.set_xscale("log")
    ax.set_xlabel("rows N")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=7.5, loc="left", color=INK)


def save(fig, stem):
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.82))
    fig.savefig(HERE / f"{stem}.pdf")
    fig.savefig(HERE / f"{stem}.png", dpi=200)


def probe_pages(name):
    rows = rows_of(name)
    if not rows:
        return None
    pages = rows[0]["pages"]
    leaves = pages.get("leaves", 0)
    blocks = pages.get("nodeslk", 0)
    banded = sum(
        v for k, v in pages.items() if k.startswith("nodes") and k != "nodeslk"
    )
    return rows[0]["ios"], leaves, blocks, banded


def panel_composition(ax):
    bars = [
        ("r13", "probe_r13_1e7.jsonl"),
        ("new", "probe_final_1e7.jsonl"),
        ("r13", "probe_r13_1e8.jsonl"),
        ("new", "probe_final_1e8.jsonl"),
    ]
    x = np.array([0.0, 1.0, 2.6, 3.6])
    bottoms = np.zeros(len(bars))
    parts = [
        (1, "leaf pages", BLUE),
        (3, "24-B node pages", ORANGE),
        (2, "block pages", AQUA),
    ]
    data = [probe_pages(f) for _, f in bars]
    for idx, label, color in parts:
        vals = np.array([d[idx] / 1000 if d else np.nan for d in data])
        ax.bar(x, vals, 0.75, bottom=bottoms, color=color, label=label)
        bottoms = bottoms + np.nan_to_num(vals)
    reads = [d[0] / 1000 if d else np.nan for d in data]
    ax.plot(x, reads, "_", color=INK, markersize=16, mew=2.0, label="device reads")
    for xi, r in zip(x, reads):
        ax.text(xi, max(r, 0) + 0.06, f"{r:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [b[0] for b in bars])
    ax.text(
        0.5,
        -0.33,
        "$N=10^7$",
        ha="center",
        fontsize=7,
        color=MUTED,
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        3.1,
        -0.33,
        "$N=10^8$",
        ha="center",
        fontsize=7,
        color=MUTED,
        transform=ax.get_xaxis_transform(),
    )
    ax.set_ylabel("4 KB pages (bars), reads (ticks) / point")
    ax.set_title("(b) Pages and reads, cold batch", fontsize=7.5, loc="left", color=INK)
    ax.set_ylim(0, 3.1)
    ax.legend(
        loc="upper left", fontsize=5.8, ncol=2, handlelength=1.2, columnspacing=0.8
    )


def fig_queries():
    fig, axes = plt.subplots(
        1, 4, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1.15, 1, 1]}
    )
    compare(axes[0], lambda r: r["post_per_point_dev_read_ios"])
    logx(axes[0], "cold device reads per query point", "(a) Reads per query")
    axes[0].set_ylim(bottom=0)
    panel_composition(axes[1])
    compare(axes[2], lambda r: r["post_per_point_read_bytes"] / 1024)
    logx(axes[2], "KiB read per query point", "(c) Bytes read per query")
    axes[2].set_ylim(bottom=0)
    compare(axes[3], lambda r: r["nrmse"])
    logx(axes[3], "NRMSE of the posterior mean", "(d) Prediction error")
    axes[3].set_ylim(bottom=0)
    shared_legend(fig, axes[0])
    save(fig, "fig_queries")


def probe_value(name, key):
    rows = [r for r in rows_of(name) if r["n"] == PROBE_N]
    return rows[0][key] if rows else float("nan")


def panel_breakdown(ax):
    probes = [
        ("r13\nrun 1", "probe_add_r13_a.jsonl"),
        ("blocks\nrun 1", "probe_add_final_a.jsonl"),
        ("r13\nrun 2", "probe_add_r13_b.jsonl"),
        ("blocks\nrun 2", "probe_add_final_b.jsonl"),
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
    ax.set_ylabel("µs per added row")
    ax.set_title(
        "(c) Add time, segment $10^7\\to3\\cdot10^7$",
        fontsize=7.5,
        loc="left",
        color=INK,
    )
    ax.set_ylim(0, 6)
    ax.legend(loc="upper right", ncol=2)


def fig_adds():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    compare(axes[0], lambda r: r["add_cum_s"] / r["n"] * 1e6)
    logx(
        axes[0],
        "cumulative add time / N (µs)",
        "(a) Amortized add time (lower is better)",
    )
    axes[0].set_ylim(bottom=0)
    compare(
        axes[1],
        lambda r: (
            r["add_per_row_write_bytes"]
            - r.get("add_per_row_cancelled_write_bytes", 0.0)
        ),
        optimizer=False,
    )
    logx(axes[1], "net bytes written / row", "(b) Device writes per row (uniform)")
    axes[1].set_ylim(bottom=0)
    panel_breakdown(axes[2])
    shared_legend(fig, axes[0])
    save(fig, "fig_adds")


if __name__ == "__main__":
    fig_adds()
    fig_queries()
