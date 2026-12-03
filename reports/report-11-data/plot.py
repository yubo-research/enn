import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985"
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
NMIN = 1e4


def load(name):
    with open(HERE / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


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


def series(ax, rows, key, *, color, label, scale=1.0, style="-", marker="o", fit=True):
    ns = [r["n"] for r in rows]
    ys = [r[key] * scale for r in rows]
    ax.plot(ns, ys, style, color=color, marker=marker, label=label)
    if fit:
        overlay(ax, ns, ys, color)


def finish(ax, ylabel, title):
    ax.set_xscale("log")
    ax.set_xlabel("rows N")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    ax.set_ylim(bottom=0)


def percall_medians(rows, batch):
    out = []
    for n in sorted({r["n"] for r in rows}):
        rr = [r for r in rows if r["n"] == n and r["batch"] == batch]
        out.append({"n": n, "ios": float(np.median([r["ios"] for r in rr]))})
    return out


def fig_query(old, router, banded, percall):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25))
    panels = (
        (
            "post_per_point_dev_read_ios",
            1.0,
            "device reads per query point",
            "(a) device read operations",
        ),
        (
            "post_per_point_read_bytes",
            1 / 1024,
            "KiB read per query point",
            "(b) bytes read",
        ),
    )
    for ax, (key, scale, ylabel, title) in zip(axs, panels):
        series(
            ax,
            old,
            key,
            color=GREY,
            label="whole-file node prefetch (before)",
            scale=scale,
            style="--",
            marker="s",
            fit=False,
        )
        series(
            ax,
            router,
            key,
            color=AQUA,
            label="batched router",
            scale=scale,
            marker="^",
            fit=False,
        )
        series(
            ax,
            banded,
            key,
            color=BLUE,
            label="final (router, bands, k-fill)",
            scale=scale,
        )
        finish(ax, ylabel, title)
    axs[1].legend(loc="upper left", fontsize=5.8)
    ax = axs[2]
    series(ax, percall_medians(percall, 16), "ios", color=BLUE, label="batch of 16")
    series(
        ax,
        percall_medians(percall, 1000),
        "ios",
        color=BLUE,
        label="batch of 1,000",
        style="--",
        marker="s",
        fit=False,
    )
    finish(ax, "device reads per query", "(c) final: unshared vs. batched")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_query.pdf")
    fig.savefig(HERE / "fig_query.png", dpi=200)


def per_row_cum(rows):
    out, cum, prev = [], 0.0, 0.0
    for r in rows:
        cum += (r["add_per_row_read_bytes"] + r["add_per_row_write_bytes"]) * (
            r["n"] - prev
        )
        prev = r["n"]
        out.append(
            {"n": r["n"], "us": 1e6 * r["add_cum_s"] / r["n"], "bytes": cum / r["n"]}
        )
    return out


def fig_final(u, o):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25))
    ax = axs[0]
    series(ax, big(u), "post_s", color=BLUE, label="posterior, uniform", scale=1e3)
    series(
        ax,
        big(u),
        "draw_s",
        color=BLUE,
        label="draw, uniform",
        scale=1e3,
        style="--",
        fit=False,
    )
    series(
        ax,
        big(o),
        "post_s",
        color=ORANGE,
        label="posterior, optimizer",
        scale=1e3,
        marker="^",
    )
    series(
        ax,
        big(o),
        "draw_s",
        color=ORANGE,
        label="draw, optimizer",
        scale=1e3,
        style="--",
        marker="^",
        fit=False,
    )
    finish(ax, "ms per 1,000-point batch", "(a) genuinely cold query time")
    ax.legend(loc="upper left", fontsize=5.8)
    cu, co = big(per_row_cum(u)), big(per_row_cum(o))
    for ax, key, ylabel, title in (
        (axs[1], "us", "cumulative add time / N (us)", "(b) amortized add time"),
        (axs[2], "bytes", "cumulative device bytes / N", "(c) amortized add traffic"),
    ):
        series(ax, cu, key, color=BLUE, label="uniform")
        series(ax, co, key, color=ORANGE, label="optimizer", marker="^")
        finish(ax, ylabel, title)
    axs[2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "fig_final.pdf")
    fig.savefig(HERE / "fig_final.png", dpi=200)


def fig_throttle(rep):
    fig, ax = plt.subplots(figsize=(3.35, 2.1))
    for n, color, marker in ((1e5, GREY, "s"), (1e6, AQUA, "^"), (1e7, BLUE, "o")):
        rr = [r for r in rep if r["n"] == n]
        ax.plot(
            range(len(rr)),
            [1e3 * r["s"] for r in rr],
            "-",
            color=color,
            marker=marker,
            lw=1.0,
            label=f"N = 1e{int(math.log10(n))}",
        )
    ax.set_xlabel("cold call after build (posterior, draw alternate)")
    ax.set_ylabel("ms per 1,000-point call")
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "fig_throttle.pdf")
    fig.savefig(HERE / "fig_throttle.png", dpi=200)


def decade_rows(rows):
    by = {int(r["n"]): r for r in rows}
    cum = {int(r["n"]): r for r in per_row_cum(rows)}
    out = []
    for n in (10**5, 10**6, 10**7, 10**8):
        if n in by and n // 10 in by:
            a, b = by[n], by[n // 10]
            out.append(
                {
                    "n": n,
                    "ln": math.log(n) / math.log(n // 10),
                    "ios": a["post_per_point_dev_read_ios"]
                    / b["post_per_point_dev_read_ios"],
                    "kib": a["post_per_point_read_bytes"]
                    / b["post_per_point_read_bytes"],
                    "post": a["post_s"] / b["post_s"],
                    "draw": a["draw_s"] / b["draw_s"],
                    "add_us": cum[n]["us"] / cum[n // 10]["us"],
                    "add_b": cum[n]["bytes"] / cum[n // 10]["bytes"],
                }
            )
    return out


def main():
    u, o = load("z_uniform_nvme.jsonl"), load("z_optimizer_nvme.jsonl")
    fig_query(
        big(load("g0_uniform.jsonl")),
        big(load("f_uniform_nvme.jsonl")),
        big(u),
        load("percall_final.jsonl"),
    )
    fig_final(u, o)
    fig_throttle(load("repeat_u.jsonl"))
    for name, rows in (("uniform", u), ("optimizer", o)):
        table = decade_rows(rows)
        (HERE / f"decades_{name}.json").write_text(json.dumps(table, indent=1))
        for d in table:
            print(name, {k: round(v, 3) for k, v in d.items()})


if __name__ == "__main__":
    main()
