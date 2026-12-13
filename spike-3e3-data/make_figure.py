#!/usr/bin/env python
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLD, WARM, ORIG, INK, GRID = "#257de0", "#f47230", "#222222", "#222222", "#dddddd"


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main():
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#888888",
            "lines.linewidth": 1.4,
            "lines.markersize": 3.6,
        }
    )
    orig = [
        r
        for r in load(HERE.parent / "brief-ec2-data" / "ec2_rows.jsonl")
        if 300 <= r["n"] <= 3e4
    ]
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.45), sharex=True)
    for ax, d, tag in zip(axes, (10, 20), ("a", "b")):
        rows = load(HERE / f"d{d}_cold.jsonl")
        thr = rows[0]["exact_threshold"]
        n = [r["n"] for r in rows]
        ax.plot(
            n,
            [1e3 * r["cold_post_s"] for r in rows],
            "o-",
            color=COLD,
            label="cold",
            zorder=4,
        )
        ax.plot(
            n,
            [r["post_warm_ms"] for r in rows],
            "s-",
            color=WARM,
            label="warm",
            zorder=3,
        )
        if d == 10:
            ax.plot(
                [r["n"] for r in orig],
                [1e3 * r["post_s"] for r in orig],
                "o",
                color=ORIG,
                markerfacecolor="white",
                markersize=5,
                label="original run",
                zorder=5,
            )
        ax.axvline(thr, color=INK, linestyle=":", linewidth=0.9)
        ax.text(
            thr * 1.07,
            0.96 * ax.get_ylim()[1],
            f"N = 51,200/D = {thr:,}",
            fontsize=6.5,
            va="top",
        )
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_ylabel(f"({tag}) D = {d}\nposterior ms / 1,000 pts")
        ax.grid(True, which="major", color=GRID, linewidth=0.5)
    axes[0].legend(fontsize=6.3, frameon=False, loc="upper left")
    axes[1].set_xlabel("observations N (log scale); y linear from 0")
    fig.tight_layout(h_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_threshold.{ext}", dpi=200)


if __name__ == "__main__":
    main()
