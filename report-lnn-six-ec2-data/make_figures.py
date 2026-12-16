from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import itertools

from evals.harness.scaling_fit import shape_fit

KIND_COLOR = {"uniform": "#257de0", "optimizer": "#f47230"}
INK = "#222222"
GRID = "#dddddd"
CAP_MIB = 200_000_000 / 2**20
RUNS = (
    (10, "1e9"),
    (100, "1e8"),
    (1000, "1e7"),
)
KINDS = ("uniform", "optimizer")
OOM_AT = {("uniform", 1000): 3e5, ("optimizer", 1000): 1e4}
METRICS = (
    ("add_amort_s", 1e6, "add, total\n($\\mu$s/row)"),
    ("add_store_amort_s", 1e6, "add, store only\n($\\mu$s/row)"),
    ("post_s", 1e3, "posterior (ms)"),
    ("draw_s", 1e3, "draw (ms)"),
)

plt.rcParams.update(
    {
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.2,
        "legend.fontsize": 6.6,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "lines.markersize": 2.6,
        "pdf.fonttype": 42,
    }
)


def load(kind: str, d: int, n: str) -> list[dict]:
    path = HERE / f"{kind}-d{d}-{n}.jsonl"
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


REF_COLOR = "#9a9a9a"


def load_ref() -> list[dict]:
    path = ROOT / "report-lnn-ec2-d10-data" / "ec2_rows.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def plot_ref(ax, key: str, scale: float = 1.0) -> None:
    rows = load_ref()
    if not rows or key not in rows[0]:
        return
    ys = [r[key] * scale for r in rows]
    ax.plot(col(rows, "n"), ys, "-", color=REF_COLOR, linewidth=1.0, zorder=1)


def col(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def style(ax) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.5, 2e9)
    ax.set_xticks([1, 1e3, 1e6, 1e9])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, min_n_ticks=3))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fit_line(rows: list[dict], key: str):
    ns = col(rows, "n")
    fit = shape_fit(ns, col(rows, key), ("lnN",))
    b0, b1 = fit.coefs
    xs = [10 ** (e / 10) for e in range(91) if 10 ** (e / 10) <= max(ns) * 1.01]
    return xs, [b0 + b1 * math.log(x) for x in xs]


def all_runs() -> dict:
    return {(k, d): load(k, d, n) for d, n in RUNS for k in KINDS}


def plot_kind_times(
    ax, rows: list[dict], kind: str, d: int, key: str, scale: float
) -> None:
    ax.plot(
        col(rows, "n"),
        [v * scale for v in col(rows, key)],
        "o-",
        color=KIND_COLOR[kind],
        label=kind,
        zorder=3,
    )
    if (kind, d) in OOM_AT:
        ax.axvline(
            OOM_AT[(kind, d)], color=KIND_COLOR[kind], linestyle=":", linewidth=1.0
        )
    if len(rows) > 3:
        xs, ys = fit_line(rows, key)
        ax.plot(
            xs,
            [y * scale for y in ys],
            "--",
            color=KIND_COLOR[kind],
            linewidth=0.7,
            alpha=0.8,
            zorder=2,
        )


def label_panel(ax, i: int, j: int, last_row: int, title: str, label: str) -> None:
    if i == 0:
        ax.set_title(title)
    if j == 0:
        ax.set_ylabel(label)
    if i == last_row:
        ax.set_xlabel("observations N")


def times_panel(ax, runs: dict, d: int, key: str, scale: float) -> None:
    style(ax)
    if d == 10:
        plot_ref(ax, key, scale)
    for kind in KINDS:
        if runs[(kind, d)]:
            plot_kind_times(ax, runs[(kind, d)], kind, d, key, scale)
    ax.set_ylim(bottom=0)


def kind_handles() -> tuple[list, list]:
    handles = [
        plt.Line2D([], [], color=KIND_COLOR[k], marker="o", markersize=2.6)
        for k in KINDS
    ]
    return handles, list(KINDS)


def fig_times(runs: dict) -> None:
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(7.0, 6.4), sharex="col")
    for j, (d, n) in enumerate(RUNS):
        for i, (key, scale, label) in enumerate(METRICS):
            times_panel(axes[i][j], runs, d, key, scale)
            label_panel(
                axes[i][j], i, j, len(METRICS) - 1, f"D = {d}, N up to {n}", label
            )
    handles, labels = kind_handles()
    handles += [
        plt.Line2D([], [], color=REF_COLOR, linewidth=1.0),
        plt.Line2D([], [], color=INK, linestyle="--", linewidth=0.7),
        plt.Line2D([], [], color=INK, linestyle=":", linewidth=1.0),
    ]
    labels += [
        "uniform, 12 Dec run (commit 38f62fe)",
        r"fit $b_0 + b_1 \ln N$",
        "killed (out of memory) before reaching this N",
    ]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(h_pad=0.4, w_pad=0.6, rect=(0, 0, 1, 0.955))
    fig.savefig(HERE / "fig_times.pdf")
    fig.savefig(HERE / "fig_times.png", dpi=160)
    plt.close(fig)


PANEL_SCALE = {"add_per_row_write_bytes": 1e-3}
CLIP_BELOW_N = {"add_per_row_write_bytes": 10}


def clip_first_rows(ax, runs_d: list[list[dict]], key: str) -> None:
    scale, n_min = PANEL_SCALE.get(key, 1.0), CLIP_BELOW_N[key]
    kept = [r[key] * scale for rows in runs_d for r in rows if r["n"] >= n_min]
    top = 1.25 * max(kept)
    ax.set_ylim(0, top)
    over = {}
    for rows in runs_d:
        for r in rows:
            if r[key] * scale > top:
                over[r["n"]] = max(over.get(r["n"], 0.0), r[key] * scale)
    if not over:
        return
    ns = sorted(over)
    ax.plot(
        ns, [top] * len(ns), "^", color=INK, markersize=3.2, clip_on=False, zorder=4
    )
    text = "off scale: " + ", ".join(
        f"N={n:g}: {over[n]:,.{0 if over[n] >= 100 else 1}f}" for n in ns
    )
    ax.annotate(
        text,
        (ns[-1], top),
        xytext=(6, -3),
        textcoords="offset points",
        fontsize=5.6,
        color=INK,
        va="top",
    )


MECH_PANELS = (
    ("post_per_point_dev_read_ios", "device reads\nper posterior point"),
    ("add_per_row_write_bytes", "kB written\nper added row"),
    ("mem_anon_mib", "anonymous memory\nat checkpoint (MiB)"),
)


def mark_oom(ax, d: int) -> None:
    for k in KINDS:
        if (k, d) in OOM_AT:
            ax.axvline(
                OOM_AT[(k, d)], color=KIND_COLOR[k], linestyle=":", linewidth=1.0
            )


def set_mech_ylim(ax, runs: dict, d: int, key: str) -> None:
    if key in CLIP_BELOW_N:
        clip_first_rows(ax, [runs[(k, d)] for k in KINDS], key)
    elif key == "mem_anon_mib":
        ax.axhline(CAP_MIB, color=INK, linewidth=0.7, linestyle=":")
        ax.set_ylim(0, CAP_MIB * 1.12)
    else:
        ax.set_ylim(bottom=0)


def mech_panel(ax, runs: dict, d: int, key: str) -> None:
    style(ax)
    scale = PANEL_SCALE.get(key, 1.0)
    for kind in KINDS:
        rows = runs[(kind, d)]
        if rows:
            ax.plot(
                col(rows, "n"),
                [v * scale for v in col(rows, key)],
                "o-",
                color=KIND_COLOR[kind],
                label=kind,
            )
    if d == 10:
        plot_ref(ax, key, scale)
    mark_oom(ax, d)
    set_mech_ylim(ax, runs, d, key)


def fig_mechanism(runs: dict) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(7.0, 4.4), sharex="col")
    for j, (d, n) in enumerate(RUNS):
        for i, (key, label) in enumerate(MECH_PANELS):
            mech_panel(axes[i][j], runs, d, key)
            label_panel(axes[i][j], i, j, 2, f"D = {d}, N up to {n}", label)
    handles, labels = kind_handles()
    handles += [
        plt.Line2D([], [], color=REF_COLOR, linewidth=1.0),
        plt.Line2D([], [], color=INK, linestyle=":", linewidth=1.0),
    ]
    labels += ["uniform, 12 Dec run (38f62fe)", "killed (out of memory) / memory cap"]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(h_pad=0.4, w_pad=0.6, rect=(0, 0, 1, 0.95))
    fig.savefig(HERE / "fig_mechanism.pdf")
    fig.savefig(HERE / "fig_mechanism.png", dpi=160)
    plt.close(fig)


REMOTE_BASELINE_GAP_MIB = 83.0 - 51.4


def fig_oom() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    style(ax)
    ax.set_xlim(0.5, 1e6)
    ax.set_xticks([1, 1e2, 1e4, 1e6])
    for kind in KINDS:
        path = HERE / f"local_mem_{kind}_d1000.jsonl"
        rows = [
            json.loads(x) for x in path.read_text().splitlines() if x.startswith("{")
        ]
        adds = [r for r in rows if r["phase"] == "add_to"]
        ax.plot(
            [r["n"] for r in adds],
            [r["peak_mib"] for r in adds],
            "o-",
            color=KIND_COLOR[kind],
            label=f"{kind}: peak during adds",
        )
        ax.plot(
            [r["n"] for r in adds],
            [r["end_mib"] for r in adds],
            "o--",
            color=KIND_COLOR[kind],
            linewidth=0.8,
            markersize=1.8,
            label=f"{kind}: after adds",
        )
        ax.axvline(
            OOM_AT[(kind, 1000)], color=KIND_COLOR[kind], linestyle=":", linewidth=1.0
        )
    ax.axhline(
        CAP_MIB - REMOTE_BASELINE_GAP_MIB, color=INK, linestyle=":", linewidth=0.8
    )
    ax.text(
        0.7,
        CAP_MIB - REMOTE_BASELINE_GAP_MIB + 3,
        "cap minus 32 MiB remote/local gap",
        fontsize=5.8,
        color=INK,
    )
    ax.set_ylim(0, 200)
    ax.set_xlabel("observations N (checkpoint the adds lead to)")
    ax.set_ylabel("anonymous memory, local (MiB)")
    ax.legend(loc="center left", frameon=False, fontsize=5.6)
    fig.tight_layout()
    fig.savefig(HERE / "fig_oom.pdf")
    fig.savefig(HERE / "fig_oom.png", dpi=160)
    plt.close(fig)


def max_step(rows: list[dict], key: str, n_min: float) -> tuple[float, float]:
    worst, at = 0.0, math.nan
    for a, b in itertools.pairwise(rows):
        if a["n"] < n_min or a[key] <= 0:
            continue
        r = b[key] / a[key]
        if r > worst:
            worst, at = r, b["n"]
    return worst, at


def summary(runs: dict) -> dict:
    out = {}
    for (kind, d), rows in runs.items():
        if not rows:
            continue
        last = rows[-1]
        s = {
            "rows": len(rows),
            "last_n": last["n"],
            "add_cum_s": last["add_cum_s"],
            "mem_peak_mib_max": max(col(rows, "mem_peak_mib")),
            "nrmse_last": last["nrmse"],
        }
        for key, _, _ in METRICS:
            fit = shape_fit(col(rows, "n"), col(rows, key), ("lnN",))
            lin = shape_fit(col(rows, "n"), col(rows, key), ("N",))
            fit_big = shape_fit(
                [r["n"] for r in rows if r["n"] >= 1e3],
                [r[key] for r in rows if r["n"] >= 1e3],
                ("lnN",),
            )
            step, at = max_step(rows, key, 1e3)
            s[key] = {
                "last": last[key],
                "at_1e3": next((r[key] for r in rows if r["n"] == 1e3), math.nan),
                "lnN_err": fit.rms_log,
                "lin_err": lin.rms_log,
                "lnN_err_ge1e3": fit_big.rms_log,
                "coefs": fit.coefs,
                "max_halfdecade_ratio_ge1e3": step,
                "max_ratio_at_n": at,
                "by_n": {f"{r['n']:.0e}": r[key] for r in rows},
            }
        s["post_dev_reads_by_n"] = {
            f"{r['n']:.0e}": r["post_per_point_dev_read_ios"] for r in rows
        }
        out[f"{kind}-d{d}"] = s
    return out


def growth_table(runs: dict) -> list[dict]:
    out = []
    for d, n in RUNS:
        for kind in KINDS:
            rows = runs[(kind, d)]
            if not rows:
                continue
            last = rows[-1]
            base = next((r for r in rows if r["n"] == 1e4), None)
            g = {
                "kind": kind,
                "d": d,
                "target": float(n),
                "n_max": last["n"],
                "oom": (kind, d) in OOM_AT,
                "nrmse": last["nrmse"],
                "mem_anon_max": max(col(rows, "mem_anon_mib")),
                "lnN_ratio": math.log(last["n"]) / math.log(1e4) if base else math.nan,
            }
            for key in (
                "add_store_amort_s",
                "add_amort_s",
                "post_s",
                "draw_s",
                "post_per_point_dev_read_ios",
            ):
                g[key] = last[key]
                g[key + "_growth"] = (
                    last[key] / base[key] if base and base[key] > 0 else math.nan
                )
            out.append(g)
    return out


def main() -> None:
    runs = all_runs()
    fig_times(runs)
    fig_mechanism(runs)
    fig_oom()
    (HERE / "summary.json").write_text(json.dumps(summary(runs), indent=1))
    table = growth_table(runs)
    (HERE / "growth.json").write_text(json.dumps(table, indent=1))
    for g in table:
        print(
            f"{g['kind']:9s} D={g['d']:4d} n_max={g['n_max']:.0e} oom={g['oom']} lnN x{g['lnN_ratio']:.2f} "
            f"post {g['post_s'] * 1e3:.0f} ms x{g['post_s_growth']:.1f} draw {g['draw_s'] * 1e3:.0f} ms x{g['draw_s_growth']:.1f} "
            f"add {g['add_store_amort_s'] * 1e6:.0f} us x{g['add_store_amort_s_growth']:.1f} reads/pt {g['post_per_point_dev_read_ios']:.2f} "
            f"nrmse {g['nrmse']:.3f} anon_max {g['mem_anon_max']:.0f}"
        )
    for (kind, d), rows in runs.items():
        print(kind, d, len(rows), rows[-1]["n"] if rows else None)


if __name__ == "__main__":
    main()
