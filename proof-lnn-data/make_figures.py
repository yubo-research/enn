import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"u": "#2a78d6", "o": "#eb6834", "e": "#1baf7a"}
INK, INK2 = "#0b0b0b", "#52514e"


def load(f):
    return [json.loads(l) for l in Path(f).read_text().splitlines()]


sets = [
    ("uniform, NVMe, to 1e8", "fin2_uniform.jsonl", C["u"], "o"),
    ("optimizer, NVMe, to 1e8", "fin2_optimizer.jsonl", C["o"], "s"),
    ("uniform, EBS, to 1e9", "seg1_uniform_1e9.jsonl", C["e"], "^"),
]
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
    }
)


def style(ax):
    ax.set_xscale("log")
    ax.grid(True, color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fits = {}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
for name, f, col, mk in sets:
    rs = [r for r in load(f) if r["n"] >= 1e4]
    n = np.array([r["n"] for r in rs])
    io = np.array(
        [
            (r["add_per_row_write_bytes"] + r["add_per_row_read_bytes"]) / 4096
            for r in rs
        ]
    )
    us = np.array([1e6 * r["add_cum_s"] / r["n"] for r in rs])
    for ax, y in ((axs[0], io), (axs[1], us)):
        ax.plot(n, y, color=col, lw=2, marker=mk, ms=4, label=name)
    m = n >= 1e5
    b, a = np.polyfit(np.log(n[m]), io[m], 1)
    pred = a + b * np.log(n[m])
    r2 = 1 - ((io[m] - pred) ** 2).sum() / ((io[m] - io[m].mean()) ** 2).sum()
    fits[name] = {
        "a": a,
        "b": b,
        "r2": r2,
        "nmax": float(n.max()),
        "io_max": float(io[-1]),
        "us_max": float(us[-1]),
    }
for ax in axs:
    style(ax)
    ax.set_xlabel("rows N (log scale)")
axs[0].set_ylabel("4 KiB pages moved per add")
axs[0].set_title("(a) add I/O per row (lower is better)", fontsize=8, color=INK)
axs[1].set_ylabel("µs per add (cumulative mean)")
axs[1].set_title("(b) add time per row (lower is better)", fontsize=8, color=INK)
axs[1].set_yscale("log")
axs[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig("fig_adds.pdf")
fig.savefig("fig_adds.png", dpi=150)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
for name, f, col, mk in sets:
    rs = [r for r in load(f) if r["n"] >= 1e4]
    n = np.array([r["n"] for r in rs])
    axs[0].plot(
        n,
        [r["post_per_point_syscr"] for r in rs],
        color=col,
        lw=2,
        marker=mk,
        ms=4,
        label=name,
    )
    axs[1].plot(
        n,
        [r["post_per_point_dev_read_ios"] for r in rs],
        color=col,
        lw=2,
        marker=mk,
        ms=4,
        label=name,
    )
for ax in axs:
    style(ax)
    ax.set_xlabel("rows N (log scale)")
    ax.set_ylim(bottom=0)
axs[0].set_ylabel("read() calls per query")
axs[0].set_title("(a) leaf reads per query (cold)", fontsize=8, color=INK)
axs[1].set_ylabel("device reads per query")
axs[1].set_title("(b) device reads per query (cold)", fontsize=8, color=INK)
axs[1].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig("fig_queries.pdf")
fig.savefig("fig_queries.png", dpi=150)
Path("fits.json").write_text(json.dumps(fits, indent=1))
for k, v in fits.items():
    print(k, {a: round(b, 4) for a, b in v.items()})
for f in ("manifest_enn_lnn_scal.json", "manifest_u7.json", "manifest_sb.json"):
    try:
        m = json.loads(Path(f).read_text())
    except FileNotFoundError:
        continue
    runs = sum(len(l) for l in m["levels"])
    L = sum(1 for l in m["levels"] if l)
    print(
        f,
        "N",
        m["indexed_rows"],
        "runs",
        runs,
        "nonempty levels",
        L,
        "max/level",
        max(len(l) for l in m["levels"]),
        "ln N",
        round(math.log(m["indexed_rows"]), 2),
        "block MB",
        round(sum(r["block_bytes"] for l in m["levels"] for r in l) / 1e6, 1),
    )
