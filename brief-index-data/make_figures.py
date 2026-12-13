#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INDEX = "#257de0"
DEFAULT = "#9a9a9a"
INK = "#222222"
GRID = "#dddddd"
SCAN_ROWS = 51_200 // 10
N_MAX = 1e7

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.4,
        "lines.markersize": 3.2,
        "pdf.fonttype": 42,
    }
)

PANELS = (
    ("add_amort_s", 1e6, "add\n(µs per row)"),
    ("post_s", 1e3, "posterior\n(ms per 1,000 pts)"),
    ("draw_s", 1e3, "draw (ms per\n1,000 pts × 10)"),
)


def load(name: str) -> list[dict]:
    rows = [json.loads(s) for s in (HERE / name).read_text().splitlines() if s.strip()]
    return [r for r in rows if r["n"] <= N_MAX]


def col(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def style(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks([10.0**k for k in range(8)])
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_times(idx: list[dict], dflt: list[dict]) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(3.35, 4.0), sharex=True)
    for ax, (key, scale, label) in zip(axes, PANELS):
        style(ax)
        ax.axvspan(0.7, SCAN_ROWS, color="#f2f2f2", zorder=0, linewidth=0)
        ax.plot(
            col(dflt, "n"),
            [v * scale for v in col(dflt, key)],
            "s--",
            color=DEFAULT,
            markerfacecolor="white",
            linewidth=1.0,
            label="default (scans when N ≤ 5,120)",
            zorder=3,
        )
        ax.plot(
            col(idx, "n"),
            [v * scale for v in col(idx, key)],
            "o-",
            color=INDEX,
            label="index only (ENN_EXACT_SCAN=never)",
            zorder=4,
        )
        ax.set_ylim(0, None)
        ax.set_xlim(0.7, N_MAX * 1.4)
        ax.set_ylabel(label)
    axes[1].text(
        0.03,
        0.97,
        "shaded: N ≤ 5,120,\nwhere the default\npath scans\n(lower is better)",
        transform=axes[1].transAxes,
        fontsize=6.2,
        color=INK,
        va="top",
        ha="left",
    )
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="upper center",
        ncol=1,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    axes[-1].set_xlabel("observations N (log scale); all y axes linear, from 0")
    fig.tight_layout(h_pad=0.5, rect=(0, 0, 1, 0.925))
    fig.savefig(HERE / "fig_times.pdf")
    fig.savefig(HERE / "fig_times.png", dpi=200)
    plt.close(fig)


def summary(idx: list[dict], dflt: list[dict]) -> dict:
    by_d = {r["n"]: r for r in dflt}
    keys = (
        "add_amort_s",
        "post_s",
        "draw_s",
        "post_warm_s",
        "draw_warm_s",
        "nrmse",
        "mem_peak_mib",
        "post_per_point_dev_read_ios",
    )
    out = {
        "rows": [],
        "mem_peak_mib_max": max(col(idx, "mem_peak_mib")),
        "add_cum_s_last": idx[-1]["add_cum_s"],
    }
    for r in idx:
        d = by_d.get(r["n"], {})
        out["rows"].append(
            {
                "n": r["n"],
                **{k: r.get(k) for k in keys},
                **{f"default_{k}": d.get(k) for k in keys},
            }
        )
    big = [r for r in idx if r["n"] >= 1e4]
    for key in ("add_amort_s", "post_s", "draw_s"):
        out[f"{key}_range_ge_1e4"] = [
            min(r[key] for r in big),
            max(r[key] for r in big),
        ]
        out[f"{key}_max"] = max((r[key], r["n"]) for r in idx)
    return out


def main() -> None:
    idx, dflt = load("index_rows.jsonl"), load("default_rows_1e9.jsonl")
    fig_times(idx, dflt)
    s = summary(idx, dflt)
    (HERE / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
