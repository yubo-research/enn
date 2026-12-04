import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
NMIN = 1e6
EBS = [
    ("r15_uniform_1e9_ebs.jsonl", BLUE, "o", "report 15"),
    ("s1_uniform_3e8_partial.jsonl", AQUA, "^", "this report, first run (stopped)"),
    ("s2_uniform_1e9.jsonl", ORANGE, "s", "this report"),
]


def rows_of(name):
    path = HERE / name
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        r for r in (json.loads(x) for x in lines if x.startswith("{")) if r["n"] >= NMIN
    ]


def panel(ax, fn, ylabel, title):
    for name, color, marker, label in EBS:
        rows = rows_of(name)
        if rows:
            ax.plot(
                [r["n"] for r in rows],
                [fn(r) for r in rows],
                color=color,
                marker=marker,
                label=label,
            )
    ax.set_xscale("log")
    ax.set_xlabel("rows N (log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=7.5, color=INK)
    ax.set_ylim(bottom=0)


fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.25))
panel(
    axs[0],
    lambda r: 1e6 * r["add_cum_s"] / r["n"],
    "µs per add (cumulative mean)",
    "(a) add time",
)
panel(
    axs[1],
    lambda r: r["add_per_row_write_bytes"] + r["add_per_row_read_bytes"],
    "bytes written + read per added row",
    "(b) add I/O per row",
)
panel(
    axs[2],
    lambda r: r["post_per_point_dev_read_ios"],
    "device reads per query point",
    "(c) cold query reads",
)
axs[0].legend(loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "fig_ebs.pdf")
fig.savefig(HERE / "fig_ebs.png", dpi=160)
