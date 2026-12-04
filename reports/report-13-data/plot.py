import json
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
PROBE_N = 30_000_000


def checkpoints(name, min_n=0.0):
    path = HERE / name
    if not path.exists():
        return []
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r["n"] >= min_n]


def series(ax, rows, fn, *, color, label, style="-", marker="o"):
    rows = [r for r in rows if r["n"] >= NMIN]
    if not rows:
        return
    ax.plot(
        [r["n"] for r in rows],
        [fn(r) for r in rows],
        linestyle=style,
        color=color,
        marker=marker,
        label=label,
    )


def cum_us(r):
    return r["add_cum_s"] / r["n"] * 1e6


def net_write(r):
    return r["add_per_row_write_bytes"] - r.get(
        "add_per_row_cancelled_write_bytes", 0.0
    )


def logx(ax, ylabel, title):
    ax.set_xscale("log")
    ax.set_xlabel("rows N")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=7.5, loc="left", color=INK)


def compare(ax, fn, *, optimizer=True, ebs=True):
    series(
        ax, checkpoints("r12_uniform.jsonl"), fn, color=BLUE, label="report 12, uniform"
    )
    series(
        ax,
        checkpoints("final_uniform.jsonl"),
        fn,
        color=ORANGE,
        label="this report, uniform",
    )
    if optimizer:
        series(
            ax,
            checkpoints("r12_optimizer.jsonl"),
            fn,
            color=BLUE,
            label="report 12, optimizer",
            style="--",
            marker="s",
        )
        series(
            ax,
            checkpoints("final_optimizer.jsonl"),
            fn,
            color=ORANGE,
            label="this report, optimizer",
            style="--",
            marker="s",
        )
    if ebs:
        series(
            ax,
            checkpoints("r12_uniform_1e9_ebs.jsonl"),
            fn,
            color=BLUE,
            label="report 12, uniform, EBS (to $10^9$)",
            style=":",
            marker="x",
        )
        series(
            ax,
            checkpoints("final_uniform_1e9_ebs.jsonl"),
            fn,
            color=ORANGE,
            label="this report, uniform, EBS (to $10^9$)",
            style=":",
            marker="x",
        )


def probe_value(name, key):
    rows = [r for r in checkpoints(name) if r["n"] == PROBE_N]
    return rows[0][key] if rows else float("nan")


def panel_breakdown(ax):
    probes = [
        ("r12\nrun 1", "probe_fin1_a.jsonl"),
        ("r12\nrun 2", "probe_fin1_b.jsonl"),
        ("scan\nrun 1", "probe_scan2_a.jsonl"),
        ("scan\nrun 2", "probe_scan2_b.jsonl"),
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


def save(fig, stem):
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.82))
    fig.savefig(HERE / f"{stem}.pdf")
    fig.savefig(HERE / f"{stem}.png", dpi=200)


def fig_adds():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    compare(axes[0], cum_us)
    logx(
        axes[0],
        "cumulative add time / N (µs)",
        "(a) Amortized add time (lower is better)",
    )
    axes[0].set_ylim(bottom=0)
    compare(axes[1], net_write, optimizer=False)
    logx(axes[1], "net bytes written / row", "(b) Device writes per row (uniform)")
    axes[1].set_ylim(bottom=0)
    panel_breakdown(axes[2])
    shared_legend(fig, axes[0])
    save(fig, "fig_adds")


def fig_queries():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    compare(axes[0], lambda r: r["post_per_point_dev_read_ios"])
    logx(
        axes[0],
        "cold device reads per query point",
        "(a) Reads per query (batches of 1,000)",
    )
    axes[0].set_ylim(bottom=0)
    compare(axes[1], lambda r: r["nrmse"])
    logx(
        axes[1], "NRMSE of the posterior mean", "(b) Prediction error (lower is better)"
    )
    axes[1].set_ylim(bottom=0)
    compare(axes[2], lambda r: r["mem_anon_mib"])
    logx(axes[2], "anonymous memory at checkpoint (MiB)", "(c) Process memory")
    axes[2].set_ylim(bottom=0)
    shared_legend(fig, axes[0])
    save(fig, "fig_queries")


if __name__ == "__main__":
    fig_adds()
    fig_queries()
