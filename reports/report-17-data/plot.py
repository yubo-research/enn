from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parent

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)

COLORS = {"uniform": "#1b5e91", "optimizer": "#c95b1e"}
MARKERS = {"uniform": "o", "optimizer": "s"}
LABELS = {"uniform": "Uniform", "optimizer": "Optimizer"}


def load(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def plot_adds() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), constrained_layout=True)
    panels = [
        (10, 1e9, 1e5, r"$D=10,\ N\leq 10^9$"),
        (100, 1e8, 1e4, r"$D=100,\ N\leq 10^8$"),
        (1000, 1e7, 1e4, r"$D=1000,\ N\leq 10^7$"),
    ]
    for ax, (d, max_n, fit_min, title) in zip(axes, panels, strict=True):
        for pat in ("uniform", "optimizer"):
            rows = [r for r in load(f"d{d}_{pat}") if r["n"] >= 1e4]
            ns = np.array([r["n"] for r in rows])
            ys = np.array([r["add_amort_s"] * 1e6 for r in rows])
            ax.plot(
                ns,
                ys,
                marker=MARKERS[pat],
                markersize=3.5,
                linewidth=1.4,
                color=COLORS[pat],
                label=LABELS[pat],
            )
            mask = ns >= fit_min
            if d == 10 and pat == "uniform":
                mask = ns >= 1e7
            coef = np.polyfit(np.log(ns[mask]), ys[mask], 1)
            x_fit = np.geomspace(ns[mask][0], ns[-1], 60)
            ax.plot(
                x_fit,
                coef[0] * np.log(x_fit) + coef[1],
                linestyle="--",
                linewidth=0.9,
                alpha=0.7,
                color=COLORS[pat],
            )
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel(r"$N$ (log scale)")
        ax.set_ylim(bottom=0)
        ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel(r"Amortized add ($\mu$s/row)" + "\nLower is better")
    axes[0].legend(frameon=False, loc="upper left")
    for ext in ("pdf", "png"):
        fig.savefig(DATA / f"fig_adds.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_queries() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1), constrained_layout=True)
    panels = [
        (10, r"$D=10,\ N\leq 10^9$"),
        (100, r"$D=100,\ N\leq 10^8$"),
        (1000, r"$D=1000,\ N\leq 10^7$"),
    ]
    local_d1000_n = np.array([1e4, 3e4, 1e5, 3e5, 1e6])
    local_d1000_ms = np.array([22.28, 48.88, 228.75, 101.09, 55.16])

    for col, (d, title) in enumerate(panels):
        ax_io = axes[0, col]
        ax_t = axes[1, col]
        for pat in ("uniform", "optimizer"):
            rows = [r for r in load(f"d{d}_{pat}") if r["n"] >= 1e3]
            ns = np.array([r["n"] for r in rows])
            syscr = np.array([r.get("post_per_point_syscr", np.nan) for r in rows])
            post_ms = np.array([r["post_s"] * 1e3 for r in rows])
            ax_io.plot(
                ns,
                syscr,
                marker=MARKERS[pat],
                markersize=3.2,
                linewidth=1.3,
                color=COLORS[pat],
                label=LABELS[pat],
            )
            ax_t.plot(
                ns,
                post_ms,
                marker=MARKERS[pat],
                markersize=3.2,
                linewidth=1.3,
                color=COLORS[pat],
                label=LABELS[pat],
            )
        if d == 1000:
            ax_t.plot(
                local_d1000_n,
                local_d1000_ms,
                marker="^",
                markersize=3.5,
                linewidth=1.2,
                linestyle=":",
                color="#2c7a3f",
                label="Local cgroup v2 (opt)",
            )
        ax_io.axhline(1.0, color="#666666", linestyle=":", linewidth=0.8)
        ax_io.set_xscale("log")
        ax_io.set_ylim(-0.05, 1.30)
        ax_io.set_title(title)
        ax_io.grid(True, which="major", alpha=0.25, linewidth=0.5)

        ax_t.set_xscale("log")
        ax_t.set_yscale("log")
        ax_t.set_ylim(2, 6e4)
        ax_t.set_xlabel(r"$N$ (log scale)")
        ax_t.grid(True, which="major", alpha=0.25, linewidth=0.5)

    axes[0, 0].set_ylabel("Leaf reads / query\nLower is better")
    axes[1, 0].set_ylabel("Posterior 1k pts (ms)\nLower is better")
    axes[0, 0].legend(frameon=False, loc="lower right")
    axes[1, 2].legend(frameon=False, loc="upper left", fontsize=6.5)
    for ext in ("pdf", "png"):
        fig.savefig(DATA / f"fig_queries.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_adds()
    plot_queries()
    print("Wrote fig_adds and fig_queries.")
