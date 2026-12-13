#!/usr/bin/env python
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from evals.harness.scaling_fit import shape_fit

EC2 = "#257de0"
REF = "#f47230"
INK = "#222222"
GRID = "#dddddd"
CAP_MIB = 200_000_000 / 2**20
ANCHOR_N = 1e4
BYTES_YMAX = 400.0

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


def load() -> list[dict]:
    lines = (HERE / "ec2_rows.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def col(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def style(ax) -> None:
    ax.set_xscale("log")
    ax.set_xticks([10.0**k for k in range(10)])
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def xs_grid(n_max: float, lo: float = 1.0) -> list[float]:
    return [x for x in (10 ** (e / 10) for e in range(91)) if lo <= x <= n_max * 1.01]


PANELS = (
    ("add_amort_s", 1e6, "add\n(µs per row)"),
    ("post_s", 1e3, "posterior\n(ms per 1,000 pts)"),
    ("draw_s", 1e3, "draw (ms per\n1,000 pts × 10)"),
)


def fig_times(rows: list[dict]) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(3.35, 4.7), sharex=True)
    n = col(rows, "n")
    for ax, (key, scale, label) in zip(axes, PANELS):
        style(ax)
        y = col(rows, key)
        b0, b1 = shape_fit(n, y, ("lnN",)).coefs
        xs = xs_grid(max(n))
        ax.plot(
            xs,
            [(b0 + b1 * math.log(x)) * scale for x in xs],
            "--",
            color=INK,
            linewidth=0.9,
            label=r"fit $b_0+b_1\ln N$ (all points)",
            zorder=3,
        )
        if key != "add_amort_s":
            y_anchor = y[n.index(ANCHOR_N)]
            c = y_anchor / math.log(ANCHOR_N)
            xr = xs_grid(max(n), lo=ANCHOR_N)
            ax.plot(
                xr,
                [c * math.log(x) * scale for x in xr],
                ":",
                color=REF,
                linewidth=1.3,
                label=r"pure $\ln N$ growth from $N=10^4$",
                zorder=2,
            )
        ax.plot(
            n, [v * scale for v in y], "o-", color=EC2, label="EC2 measured", zorder=4
        )
        ax.set_ylim(0, None)
        ax.set_ylabel(label)
    handles, labels = axes[1].get_legend_handles_labels()
    order = [
        labels.index(s)
        for s in (
            "EC2 measured",
            r"fit $b_0+b_1\ln N$ (all points)",
            r"pure $\ln N$ growth from $N=10^4$",
        )
    ]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        ncol=2,
        frameon=False,
        handlelength=2.2,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.0,
    )
    axes[-1].set_xlabel("observations N (log scale); all y axes linear, from 0")
    fig.tight_layout(h_pad=0.5, rect=(0, 0, 1, 0.925))
    fig.savefig(HERE / "fig_times.pdf")
    fig.savefig(HERE / "fig_times.png", dpi=200)
    plt.close(fig)


def fig_mechanism(rows: list[dict]) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(3.35, 4.0), sharex=True)
    n = col(rows, "n")

    ax = axes[0]
    style(ax)
    ax.plot(n, col(rows, "post_per_point_dev_read_ios"), "o-", color=EC2)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("device reads per\nposterior point")

    ax = axes[1]
    style(ax)
    wb = col(rows, "add_per_row_write_bytes")
    inside = [(x, v) for x, v in zip(n, wb) if v <= BYTES_YMAX]
    outside = [(x, v) for x, v in zip(n, wb) if v > BYTES_YMAX]
    ax.plot([p[0] for p in inside], [p[1] for p in inside], "o-", color=EC2)
    ax.plot(
        [p[0] for p in outside],
        [BYTES_YMAX * 0.97] * len(outside),
        "^",
        color=EC2,
        markerfacecolor="white",
        clip_on=False,
    )
    ax.text(
        1.5e3,
        BYTES_YMAX * 0.97,
        f"△ = N ≤ {max(p[0] for p in outside):.0f}: off scale\n"
        f"({outside[0][1] / 1e3:.0f} kB at N = 1)",
        fontsize=6.3,
        color=INK,
        va="top",
    )
    ax.set_ylim(0, BYTES_YMAX)
    ax.set_ylabel("bytes written\nper added row")

    ax = axes[2]
    style(ax)
    ax.plot(n, col(rows, "mem_peak_mib"), "o-", color=EC2)
    ax.axhline(CAP_MIB, color=INK, linewidth=0.8, linestyle=":")
    ax.text(
        1.2,
        CAP_MIB - 8,
        f"cap {CAP_MIB:.0f} MiB (200 MB)",
        va="top",
        fontsize=6.4,
        color=INK,
    )
    ax.set_ylim(0, CAP_MIB * 1.12)
    ax.set_ylabel("cgroup peak\nmemory (MiB)")
    ax.set_xlabel("observations N (log scale); all y axes linear, from 0")
    fig.tight_layout(h_pad=0.5)
    fig.savefig(HERE / "fig_mechanism.pdf")
    fig.savefig(HERE / "fig_mechanism.png", dpi=200)
    plt.close(fig)


def summary(rows: list[dict]) -> dict:
    n = col(rows, "n")
    last = rows[-1]
    by_n = {r["n"]: r for r in rows}
    out = {
        "last_n": last["n"],
        "add_cum_s": last["add_cum_s"],
        "mem_peak_mib_max": max(col(rows, "mem_peak_mib")),
        "lnN_ratio_1e4_to_1e9": math.log(1e9) / math.log(1e4),
    }
    for key in ("add_amort_s", "post_s", "draw_s"):
        y = col(rows, key)
        fit = shape_fit(n, y, ("lnN",))
        lin = shape_fit(n, y, ("N",))
        out[key] = {
            "last": last[key],
            "ratio_1e4_to_1e9": by_n[1e9][key] / by_n[1e4][key],
            "range_ge_1e4": [
                min(r[key] for r in rows if r["n"] >= 1e4),
                max(r[key] for r in rows if r["n"] >= 1e4),
            ],
            "lnN_coefs": fit.coefs,
            "lnN_rms_log": fit.rms_log,
            "lin_rms_log": lin.rms_log,
            "fit_at_1e9": fit.coefs[0] + fit.coefs[1] * math.log(1e9),
            "pure_lnN_from_1e4_at_1e9": by_n[1e4][key] * math.log(1e9) / math.log(1e4),
        }
    return out


def main() -> None:
    rows = load()
    fig_times(rows)
    fig_mechanism(rows)
    s = summary(rows)
    (HERE / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
