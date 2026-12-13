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
MODAL = "#f47230"
INK = "#222222"
GRID = "#dddddd"
CAP_MIB = 200_000_000 / 2**20

plt.rcParams.update(
    {
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 7.5,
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


def load(name: str) -> list[dict]:
    path = HERE / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def col(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def style(ax) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fit_curve(rows: list[dict], key: str):
    ns = col(rows, "n")
    fit = shape_fit(ns, col(rows, key), ("lnN",))
    b0, b1 = fit.coefs
    xs = [10 ** (e / 10) for e in range(91)]
    xs = [x for x in xs if x <= max(ns) * 1.01]
    return fit, xs, [b0 + b1 * math.log(x) for x in xs]


PANELS = (
    ("add_amort_s", 1e6, r"add ($\mu$s/row)"),
    ("post_s", 1e3, "posterior (ms)"),
    ("draw_s", 1e3, "draw (ms)"),
)


def fig_times(ec2: list[dict], modal: list[dict]) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(3.35, 4.6), sharex=True)
    for ax, (key, scale, label) in zip(axes, PANELS):
        style(ax)
        ax.plot(
            col(modal, "n"),
            [v * scale for v in col(modal, key)],
            "o-",
            color=MODAL,
            label="Modal (gVisor, RAM-backed disk)",
            zorder=2,
        )
        ax.plot(
            col(ec2, "n"),
            [v * scale for v in col(ec2, key)],
            "o-",
            color=EC2,
            label="EC2 i4i.large (instance NVMe)",
            zorder=3,
        )
        _, xs, ys = fit_curve(ec2, key)
        ax.plot(
            xs,
            [y * scale for y in ys],
            "--",
            color=INK,
            linewidth=0.9,
            label=r"EC2 fit $b_0+b_1\ln N$",
            zorder=4,
        )
        ax.set_ylabel(label)
        if key == "post_s":
            ax.annotate(
                "Modal: store outgrows\nhost RAM; reads paged",
                xy=(3e8, 990),
                xytext=(2e4, 120),
                fontsize=6.4,
                color=INK,
                ha="center",
                arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 0.6},
            )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        handlelength=1.8,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.0,
    )
    axes[-1].set_xlabel("observations N (log scale; all y axes log scale)")
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.92))
    fig.savefig(HERE / "fig_times.pdf")
    plt.close(fig)


def fig_mechanism(ec2: list[dict]) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(3.35, 3.9), sharex=True)
    n = col(ec2, "n")
    ax = axes[0]
    style(ax)
    ax.plot(n, col(ec2, "post_per_point_dev_read_ios"), "o-", color=EC2)
    ax.set_ylabel("device reads per\nposterior point")
    ax = axes[1]
    style(ax)
    ax.plot(n, [v / 1e3 for v in col(ec2, "add_per_row_write_bytes")], "o-", color=EC2)
    ax.set_ylabel("kB written\nper added row")
    ax = axes[2]
    style(ax)
    ax.set_yscale("linear")
    ax.plot(n, col(ec2, "mem_peak_mib"), "o-", color=EC2)
    ax.axhline(CAP_MIB, color=INK, linewidth=0.8, linestyle=":")
    ax.text(
        1.2,
        CAP_MIB - 6,
        f"cap {CAP_MIB:.0f} MiB (200 MB)",
        va="top",
        fontsize=6.6,
        color=INK,
    )
    ax.set_ylim(0, CAP_MIB * 1.12)
    ax.set_ylabel("cgroup peak\nmemory (MiB)")
    ax.set_xlabel("observations N (log scale; top two y axes log scale)")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(HERE / "fig_mechanism.pdf")
    plt.close(fig)


def summary(ec2: list[dict], modal: list[dict]) -> dict:
    out = {}
    for name, rows in (("ec2", ec2), ("modal", modal)):
        last = rows[-1]
        d = {
            "last_n": last["n"],
            "add_cum_s": last["add_cum_s"],
            "mem_peak_mib_max": max(col(rows, "mem_peak_mib")),
        }
        for key in ("add_amort_s", "post_s", "draw_s"):
            d[f"{key}_last"] = last[key]
            fit = shape_fit(col(rows, "n"), col(rows, key), ("lnN",))
            lin = shape_fit(col(rows, "n"), col(rows, key), ("N",))
            d[f"{key}_lnN_err"] = fit.rms_log
            d[f"{key}_lin_err"] = lin.rms_log
            d[f"{key}_coefs"] = fit.coefs
            d[f"{key}_resid"] = dict(
                zip([f"{n:.0e}" for n in fit.ns], [round(r, 3) for r in fit.log_resid])
            )
        for key in (
            "post_s",
            "draw_s",
            "post_per_point_dev_read_ios",
            "nrmse",
            "loglik",
            "add_per_row_write_bytes",
        ):
            d[f"{key}_by_n"] = {f"{r['n']:.0e}": r[key] for r in rows}
        out[name] = d
    return out


def main() -> None:
    ec2, modal = load("ec2_rows.jsonl"), load("modal_rows.jsonl")
    fig_times(ec2, modal)
    fig_mechanism(ec2)
    (HERE / "summary.json").write_text(json.dumps(summary(ec2, modal), indent=1))
    print(f"ec2 rows {len(ec2)} (last N {ec2[-1]['n']:.0e}); modal rows {len(modal)}")


if __name__ == "__main__":
    main()
