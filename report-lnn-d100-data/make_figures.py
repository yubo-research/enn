from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from evals.harness.lnn_scaling import LNN_SHAPES, shape_fits
from evals.harness.scaling_fit import _column

OUT_DIR = Path(__file__).resolve().parent
RUN = Path("/home/dsweet/.malvinconf/logs/e8b381f3042dca29/20261205_034232_gl3dyc9j")
SERIES = {
    "uniform": (RUN / "u_d100_1e8_v6.jsonl", "#0072B2", "o", "-"),
    "optimizer": (RUN / "o_d100_1e8_v7.jsonl", "#D55E00", "s", "--"),
}
PANELS = (
    ("post_s", "posterior, 1000 points (s)"),
    ("draw_s", "10 draws, 1000 points (s)"),
    ("add_cum_s", "cumulative add time (s)"),
)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def fit_curve(rows, metric, grid):
    fit = shape_fits(rows, {metric: LNN_SHAPES[metric]})[metric]
    basis = [np.ones_like(grid)] + [_column(t, grid) for t in fit.terms]
    return sum(c * b for c, b in zip(fit.coefs, basis)), fit.rms_log


def main() -> None:
    mpl.rcParams.update(
        {
            "font.size": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.5,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    for ax, (metric, label) in zip(axes, PANELS):
        for name, (path, color, marker, ls) in SERIES.items():
            rows = load(path)
            if not rows:
                continue
            n = np.array([r["n"] for r in rows])
            v = np.array([r[metric] for r in rows])
            grid = np.logspace(0, np.log10(n.max()), 200)
            curve, err = fit_curve(rows, metric, grid)
            ax.plot(
                n,
                v,
                marker=marker,
                ms=3.2,
                lw=0,
                color=color,
                label=f"{name} (rms log err {err:.2f})",
            )
            ax.plot(grid, curve, ls=ls, lw=1.2, color=color)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("N (rows)")
        ax.set_title(label, fontsize=7.5)
        ax.legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_scaling.{ext}", dpi=200)


if __name__ == "__main__":
    main()
