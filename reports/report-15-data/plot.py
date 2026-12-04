import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report_common import jsonl_rows, plot_rows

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
        "legend.frameon": False,
        "legend.fontsize": 6.5,
    }
)
NMIN = 1e5
PROBE_N = 100_000_000


def rows_of(name):
    return jsonl_rows(HERE / name)


def series(ax, name, fn, **style):
    plot_rows(ax, [r for r in rows_of(name) if r["n"] >= NMIN], fn, **style)


def compare(ax, fn, *, optimizer=True):
    series(ax, "r14_uniform.jsonl", fn, color=BLUE, label="report 14, uniform, NVMe")
    series(
        ax, "fin2_uniform.jsonl", fn, color=ORANGE, label="this report, uniform, NVMe"
    )
    if optimizer:
        series(
            ax,
            "r14_optimizer.jsonl",
            fn,
            color=BLUE,
            label="report 14, optimizer, NVMe",
            style="--",
            marker="s",
        )
        series(
            ax,
            "fin2_optimizer.jsonl",
            fn,
            color=ORANGE,
            label="this report, optimizer, NVMe",
            style="--",
            marker="s",
        )
    series(
        ax,
        "r14_uniform_1e9_ebs.jsonl",
        fn,
        color=BLUE,
        label="report 14, uniform, EBS",
        style=":",
        marker="x",
    )
    series(
        ax,
        "seg1_uniform_1e9_ebs.jsonl",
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
    ax.set_ylim(bottom=0)


def save(fig, ax, stem):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.83))
    fig.savefig(HERE / f"{stem}.pdf")
    fig.savefig(HERE / f"{stem}.png", dpi=200)


def probe_value(name, key):
    rows = [r for r in rows_of(name) if r["n"] == PROBE_N]
    return rows[0][key] if rows else float("nan")


def panel_breakdown(ax):
    probes = [
        ("r14\nunif. a", "add_blk9_a.jsonl"),
        ("r14\nunif. b", "add_blk9_b.jsonl"),
        ("this\nunif.", "add_fin2_b.jsonl"),
        ("r14\nopt.", "add_blk9_o.jsonl"),
        ("this\nopt.", "add_fin2_o.jsonl"),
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
        "(c) Add time, $3\\cdot10^7\\to10^8$, NVMe", fontsize=7.5, loc="left", color=INK
    )
    ax.set_ylim(0, max([w for w in walls if not np.isnan(w)] + [1]) * 1.45)
    ax.legend(loc="upper right", ncol=2)


def fig_adds():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    compare(axes[0], lambda r: r["add_cum_s"] / r["n"] * 1e6)
    logx(axes[0], "cumulative add time / N (µs)", "(a) Amortized add time")
    compare(
        axes[1],
        lambda r: r["add_per_row_write_bytes"] + r["add_per_row_read_bytes"],
        optimizer=False,
    )
    logx(axes[1], "bytes written + read / added row", "(b) Add I/O per row (uniform)")
    panel_breakdown(axes[2])
    save(fig, axes[0], "fig_adds")


def fig_queries():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    compare(axes[0], lambda r: r["post_per_point_dev_read_ios"])
    logx(axes[0], "cold device reads per query point", "(a) Reads per query")
    compare(axes[1], lambda r: r["post_per_point_read_bytes"] / 1024)
    logx(axes[1], "KiB read per query point", "(b) Bytes per query")
    compare(axes[2], lambda r: r["nrmse"])
    logx(axes[2], "NRMSE of the posterior mean", "(c) Prediction error")
    save(fig, axes[0], "fig_queries")


if __name__ == "__main__":
    fig_adds()
    fig_queries()
