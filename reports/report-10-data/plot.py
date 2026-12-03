import glob
import json
import math
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#8a8985", "#eb6834", "#2a78d6"]
INK, INK2 = "#0b0b0b", "#52514e"
NMIN = 1e4


def load_runs(pattern):
    runs = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            runs.append([json.loads(line) for line in fh])
    return runs


def cum_bytes(rows):
    out, total, prev = {}, 0.0, 0
    for r in rows:
        per = r["add_per_row_read_bytes"] + r["add_per_row_write_bytes"]
        total += per * (r["n"] - prev)
        prev = r["n"]
        out[r["n"]] = total / r["n"]
    return out


def merged(runs):
    by_n = {}
    for rows in runs:
        cb = cum_bytes(rows)
        for r in rows:
            by_n.setdefault(r["n"], []).append({**r, "cum_bytes": cb[r["n"]]})
    table = []
    for n in sorted(by_n):
        group = by_n[n]
        row = {
            k: statistics.median(g[k] for g in group)
            for k in group[0]
            if isinstance(group[0][k], (int, float))
        }
        row["reps"] = len(group)
        table.append(row)
    return [r for r in table if r["n"] >= NMIN]


SPECS = [
    (
        "add",
        lambda r: r["add_row_s"] * 1e6,
        r"add time per row ($\mu$s)",
        "Add time, window median",
    ),
    (
        "addbytes",
        lambda r: r["cum_bytes"],
        "disk bytes per row",
        "Add disk traffic, cumulative / N",
    ),
    ("post", lambda r: r["post_s"] * 1e3, "ms per 1000 points", "posterior, cold"),
    (
        "draw",
        lambda r: r["draw_s"] * 1e3,
        "ms per 1000 pts x 10",
        "function draw, cold",
    ),
    (
        "qbytes",
        lambda r: r["post_per_point_read_bytes"] / 1024,
        "KiB read per point",
        "posterior disk reads",
    ),
    ("nrmse", lambda r: r["nrmse"], "NRMSE", "Prediction error"),
]


def ln_ref(ax, xs, ys):
    anchor = min(range(len(xs)), key=lambda i: abs(math.log(xs[i] / 1e5)))
    n0, y0 = xs[anchor], ys[anchor]
    ax.plot(
        xs,
        [y0 * math.log(n) / math.log(n0) for n in xs],
        ":",
        color=INK2,
        lw=1.3,
        label=r"$\propto\ln N$ (anchored at $10^5$)",
    )


def style(ax, ylabel, title):
    ax.set_xscale("log")
    ax.set_ylabel(ylabel, color=INK, fontsize=8)
    ax.set_xlabel("N (rows)", color=INK, fontsize=8)
    ax.set_title(title, fontsize=8.5, color=INK)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_ylim(bottom=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figure(out, series):
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 7.4))
    for ax, (name, key, ylabel, title) in zip(axes.flat, SPECS):
        for i, (label, rows) in enumerate(series):
            xs = [r["n"] for r in rows]
            ax.plot(
                xs,
                [key(r) for r in rows],
                "-o",
                color=COLORS[i],
                lw=1.8,
                ms=3.5,
                label=label,
            )
        if name != "nrmse":
            rows = series[-1][1]
            ln_ref(ax, [r["n"] for r in rows], [key(r) for r in rows])
        style(ax, ylabel, title)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        fontsize=7.5,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=130)


def main():
    out = sys.argv[1]
    series = []
    for arg in sys.argv[2:]:
        label, pattern = arg.split("=", 1)
        series.append((label, merged(load_runs(pattern))))
    figure(out, series)
    for label, rows in series:
        print(label)
        for r in rows:
            print(
                f"  n={r['n']:.0e} reps={r['reps']} addrow={r['add_row_s'] * 1e6:5.2f}us "
                f"cumB={r['cum_bytes']:5.0f} post={r['post_s'] * 1e3:5.1f}ms "
                f"draw={r['draw_s'] * 1e3:5.1f}ms qKiB={r['post_per_point_read_bytes'] / 1024:4.2f} "
                f"nrmse={r['nrmse']:.3f} ll={r['loglik']:.3f} anon={r['mem_anon_mib']:.0f} "
                f"peak={r['mem_peak_mib']:.0f}"
            )


if __name__ == "__main__":
    main()
