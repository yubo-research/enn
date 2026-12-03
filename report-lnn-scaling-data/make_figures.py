#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

LOG_ROOT = Path("/home/dsweet/.malvinconf/logs/e8b381f3042dca29")
LNN_RUN = LOG_ROOT / "20261203_041239_l8bbvwd0" / "_run"
BASELINE_RUN = LOG_ROOT / "20261202_210302_aiir6058" / "data"

DATA_FILES = {
    "lnn_uniform": LNN_RUN / "lnn_uniform_10m.jsonl",
    "lnn_optimizer": LNN_RUN / "lnn_optimizer_10m.jsonl",
    "ologn_uniform": BASELINE_RUN / "ologn_uniform_10m.jsonl",
    "graph_uniform": BASELINE_RUN / "graph_uniform_10m.jsonl",
}

COLORS = {
    "lnn_uniform": "#0072B2",
    "lnn_optimizer": "#009E73",
    "ologn_uniform": "#D55E00",
    "graph_uniform": "#7F7F7F",
}

STYLES = {
    "lnn_uniform": {
        "color": COLORS["lnn_uniform"],
        "marker": "o",
        "ls": "-",
        "lw": 1.8,
        "ms": 4.3,
        "label": "LNN (uniform)",
    },
    "lnn_optimizer": {
        "color": COLORS["lnn_optimizer"],
        "marker": "s",
        "ls": "--",
        "lw": 1.6,
        "ms": 4.0,
        "label": "LNN (optimizer)",
    },
    "ologn_uniform": {
        "color": COLORS["ologn_uniform"],
        "marker": "^",
        "ls": "-",
        "lw": 1.6,
        "ms": 4.3,
        "label": "OLOGN (uniform)",
    },
    "graph_uniform": {
        "color": COLORS["graph_uniform"],
        "marker": "D",
        "ls": ":",
        "lw": 1.5,
        "ms": 3.8,
        "label": "O1F_graph (uniform)",
    },
}

MODES_ORDER = ("graph_uniform", "ologn_uniform", "lnn_uniform", "lnn_optimizer")
MODES_XTICKS = [1e3, 1e4, 1e5, 1e6, 1e7]
MECH_XTICKS = [1e4, 1e5, 1e6, 1e7]
MECH_XLABEL = "Stored rows $N$ (log scale)"

MODES_PANELS = (
    {
        "key": "add_cum_s",
        "scale": 1.0,
        "title": "(a) Cumulative add time\n(lower is better)",
        "ylabel": "Cumulative time (s)",
        "ylim": (0.025, 8e3),
        "note": "3.4$\\times$ faster\nthan OLOGN",
        "xy": (1e7, 165.12),
        "xytext": (5.5e4, 0.08),
        "ha": "left",
        "rad": "arc3,rad=0.18",
    },
    {
        "key": "post_s",
        "scale": 1e3,
        "title": "(b) Posterior, 1k queries\n(lower is better)",
        "ylabel": "Latency (ms)",
        "ylim": (3.0, 1.2e5),
        "note": "974$\\times$ faster\nthan O1F_graph",
        "xy": (1e7, 44.69),
        "xytext": (1.8e6, 360.0),
        "ha": "center",
        "rad": None,
    },
    {
        "key": "draw_s",
        "scale": 1e3,
        "title": "(c) Function draw, 1k queries\n(lower is better)",
        "ylabel": "Latency (ms)",
        "ylim": (3.0, 6.0e5),
        "note": "2.6$\\times$ faster\nthan OLOGN",
        "xy": (1e7, 22.34),
        "xytext": (2.2e6, 480.0),
        "ha": "center",
        "rad": None,
    },
)

LATENCY_LINES = (
    (
        "ologn_uniform",
        "post_s",
        {"marker": "^", "ls": "-", "lw": 1.5, "ms": 4.1, "label": "OLOGN post"},
    ),
    (
        "lnn_uniform",
        "post_s",
        {"marker": "o", "ls": "-", "lw": 1.8, "ms": 4.3, "label": "LNN post (unif)"},
    ),
    (
        "lnn_optimizer",
        "post_s",
        {"marker": "s", "ls": "--", "lw": 1.5, "ms": 3.9, "label": "LNN post (opt)"},
    ),
    (
        "lnn_uniform",
        "draw_s",
        {
            "marker": "o",
            "mfc": "white",
            "ls": ":",
            "lw": 1.4,
            "ms": 4.1,
            "label": "LNN draw (unif)",
        },
    ),
)


def load_rows(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def series(
    rows: list[dict[str, float]], key: str, min_n: float = 1e3
) -> tuple[np.ndarray, np.ndarray]:
    pts = [(r["n"], r[key]) for r in rows if r["n"] >= min_n and key in r]
    return np.array([p[0] for p in pts], dtype=float), np.array(
        [p[1] for p in pts], dtype=float
    )


def configure_rc() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.3,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def label_axes(
    ax,
    title: str,
    xlabel: str,
    ylabel: str,
    xticks: list[float],
    ylim: tuple[float, float],
) -> None:
    ax.set_title(title, pad=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(xticks)
    ax.set_ylim(*ylim)


def boxed_legend(ax, fontsize: float = 6.6, handlelength: float = 1.7) -> None:
    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.9,
        edgecolor="none",
        fontsize=fontsize,
        handlelength=handlelength,
    )


def save_figure(fig, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_modes_panel(ax, data: dict[str, list[dict[str, float]]], panel: dict) -> None:
    for name in MODES_ORDER:
        n, y = series(data[name], panel["key"], min_n=1e3)
        ax.loglog(n, y * panel["scale"], **STYLES[name])
    label_axes(
        ax,
        panel["title"],
        "Stored rows $N$",
        panel["ylabel"],
        MODES_XTICKS,
        panel["ylim"],
    )
    arrow = {"arrowstyle": "->", "color": COLORS["lnn_uniform"], "lw": 0.9}
    if panel["rad"] is not None:
        arrow["connectionstyle"] = panel["rad"]
    ax.annotate(
        panel["note"],
        xy=panel["xy"],
        xytext=panel["xytext"],
        ha=panel["ha"],
        fontsize=7.2,
        color=COLORS["lnn_uniform"],
        arrowprops=arrow,
    )


def make_fig_modes(data: dict[str, list[dict[str, float]]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.40), constrained_layout=True)
    for ax, panel in zip(axes, MODES_PANELS, strict=True):
        draw_modes_panel(ax, data, panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        frameon=False,
        handlelength=2.1,
        columnspacing=1.2,
    )
    save_figure(fig, "fig_modes")


def draw_write_amplification(ax, data: dict[str, list[dict[str, float]]]) -> None:
    for name in ("ologn_uniform", "lnn_uniform", "lnn_optimizer"):
        n, w = series(data[name], "add_per_row_write_bytes", min_n=1e4)
        ax.semilogx(n, w, **STYLES[name])
    ax.axvline(1_048_576, color="#666666", ls=":", lw=1.0)
    ax.text(
        1.25e6,
        80,
        "OLOGN\nSubSplit\n(1.05M)",
        fontsize=6.6,
        color="#555555",
        ha="left",
        va="bottom",
    )
    label_axes(
        ax,
        "(a) Add write amplification\n(lower is better)",
        MECH_XLABEL,
        "Bytes written / row",
        MECH_XTICKS,
        (0, 2200),
    )
    boxed_legend(ax)


def draw_query_latency(ax, data: dict[str, list[dict[str, float]]]) -> None:
    ax.axvspan(1e6, 3e6, color="#F0E442", alpha=0.25, lw=0)
    ax.text(
        1.73e6,
        2.0,
        "200 MB\ncache limit",
        fontsize=6.6,
        color="#7A6500",
        ha="center",
        va="bottom",
    )
    for name, key, style in LATENCY_LINES:
        n, y = series(data[name], key, min_n=1e4)
        ax.semilogx(n, y * 1e3, color=COLORS[name], **style)
    label_axes(
        ax,
        "(b) Query latency vs $\\ln N$\n(lower is better)",
        MECH_XLABEL,
        "Latency, 1k queries (ms)",
        MECH_XTICKS,
        (0, 66),
    )
    boxed_legend(ax)


def draw_read_syscalls(ax, data: dict[str, list[dict[str, float]]]) -> None:
    for name in ("lnn_uniform", "lnn_optimizer"):
        n, sc = series(data[name], "post_per_point_syscr", min_n=1e4)
        ax.semilogx(n, sc, **STYLES[name])
    n_ref = np.geomspace(1e5, 1e7, 50)
    anchor_1m = next(
        r["post_per_point_syscr"] for r in data["lnn_uniform"] if r["n"] == 1e6
    )
    y_ref = anchor_1m * (np.log(n_ref) / np.log(1e6))
    ax.semilogx(
        n_ref, y_ref, color="#333333", ls="-.", lw=1.1, label="$\\propto \\ln N$ ref."
    )
    label_axes(
        ax,
        "(c) Read syscalls per query\n(lower is better)",
        MECH_XLABEL,
        "Read syscalls / query pt",
        MECH_XTICKS,
        (0, 2.35),
    )
    boxed_legend(ax, fontsize=6.7, handlelength=1.8)


def make_fig_mechanism(data: dict[str, list[dict[str, float]]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.50), constrained_layout=True)
    draw_write_amplification(axes[0], data)
    draw_query_latency(axes[1], data)
    draw_read_syscalls(axes[2], data)
    save_figure(fig, "fig_mechanism")


def main() -> None:
    configure_rc()
    data = {k: load_rows(v) for k, v in DATA_FILES.items()}
    make_fig_modes(data)
    make_fig_mechanism(data)
    print("Wrote fig_modes.{pdf,png} and fig_mechanism.{pdf,png} in", OUT_DIR)


if __name__ == "__main__":
    main()
