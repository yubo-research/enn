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
OLD = ROOT / "report-lnn-six-ec2-data"
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import importlib.util
import itertools

from evals.harness.scaling_fit import shape_fit

_spec = importlib.util.spec_from_file_location(
    "six_ec2_figures", OLD / "make_figures.py"
)
_before = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_before)
style, label_panel = _before.style, _before.label_panel

KIND_COLOR = {"uniform": "#257de0", "optimizer": "#f47230"}
KIND_MARK = {"uniform": "o", "optimizer": "s"}
INK = "#222222"
GRID = "#dddddd"
CAP_MIB = 200_000_000 / 2**20
RUNS = ((10, "1e9"), (100, "1e8"), (1000, "1e7"))
KINDS = ("uniform", "optimizer")
TIME_PANELS = (
    ("add_store_amort_s", 1e6, "add, store only\n($\\mu$s/row)", False),
    ("post_s", 1e3, "cold posterior\n(ms / 1000 points)", True),
    ("draw_s", 1e3, "cold draw\n(ms / 1000 points)", True),
)
MECH_PANELS = (
    ("post_per_point_dev_read_ios", 1.0, "device reads\nper posterior point"),
    ("add_io_kb", 1.0, "add I/O (kB read +\nwritten per row)"),
    ("mem_anon_mib", 1.0, "anonymous memory\nat checkpoint (MiB)"),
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
        "lines.markersize": 3.0,
        "pdf.fonttype": 42,
    }
)


def with_io(row: dict) -> dict:
    row["add_io_kb"] = (
        row["add_per_row_write_bytes"] + row["add_per_row_read_bytes"]
    ) / 1e3
    return row


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [with_io(json.loads(x)) for x in path.read_text().splitlines() if x.strip()]


def all_runs(base: Path) -> dict:
    return {(k, d): load(base / f"{k}-d{d}-{n}.jsonl") for d, n in RUNS for k in KINDS}


def col(rows: list[dict], key: str, scale: float = 1.0) -> list[float]:
    return [float(r[key]) * scale for r in rows]


FIT_FROM_N = 1e4


def ols(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = (
        sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
        if sxx > 0
        else 0.0
    )
    a = my - b * mx
    rms = math.sqrt(
        sum((a + b * x - y) ** 2 for x, y in zip(xs, ys, strict=True)) / len(xs)
    )
    return a, b, rms / my if my else math.nan


def tail(rows: list[dict], key: str) -> tuple[list[float], list[float]]:
    kept = [r for r in rows if r["n"] >= FIT_FROM_N]
    return col(kept, "n"), col(kept, key)


def fit_curve(rows: list[dict], key: str) -> tuple[list[float], list[float]]:
    ns, ys = tail(rows, key)
    a, b, _ = ols([math.log(n) for n in ns], ys)
    xs = [10 ** (e / 10) for e in range(40, 91) if 10 ** (e / 10) <= max(ns) * 1.01]
    return xs, [a + b * math.log(x) for x in xs]


def plot_new(ax, rows: list[dict], kind: str, key: str, scale: float) -> None:
    ax.plot(
        col(rows, "n"),
        col(rows, key, scale),
        "-",
        marker=KIND_MARK[kind],
        color=KIND_COLOR[kind],
        zorder=3,
    )
    if len(tail(rows, key)[0]) > 2:
        xs, ys = fit_curve(rows, key)
        ax.plot(
            xs,
            [y * scale for y in ys],
            ":",
            color=KIND_COLOR[kind],
            linewidth=0.8,
            zorder=2,
        )


def plot_old(ax, rows: list[dict], kind: str, key: str, scale: float) -> None:
    if rows:
        ax.plot(
            col(rows, "n"),
            col(rows, key, scale),
            "--",
            color=KIND_COLOR[kind],
            linewidth=0.8,
            alpha=0.55,
            zorder=1,
        )


def legend(fig, extra: list[tuple]) -> None:
    handles = [
        plt.Line2D([], [], color=KIND_COLOR[k], marker=KIND_MARK[k]) for k in KINDS
    ]
    labels = [f"{k}, this work" for k in KINDS]
    for style_kw, text in extra:
        handles.append(plt.Line2D([], [], color=INK, **style_kw))
        labels.append(text)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=160)
    plt.close(fig)


def times_panel(ax, series: list[tuple], key: str, scale: float) -> None:
    style(ax)
    for rows_new, rows_old, kind in series:
        plot_new(ax, rows_new, kind, key, scale)
        plot_old(ax, rows_old, kind, key, scale)
    ax.set_ylim(bottom=0)


def fig_times(new: dict, old: dict) -> None:
    fig, axes = plt.subplots(len(TIME_PANELS), 3, figsize=(7.0, 5.0), sharex="col")
    for j, (d, n) in enumerate(RUNS):
        for i, (key, scale, label, compare) in enumerate(TIME_PANELS):
            times_panel(
                axes[i][j],
                [(new[(k, d)], old[(k, d)] if compare else [], k) for k in KINDS],
                key,
                scale,
            )
            label_panel(
                axes[i][j], i, j, len(TIME_PANELS) - 1, f"D = {d}, N up to {n}", label
            )
    legend(
        fig,
        [
            (
                {"linestyle": "--", "linewidth": 0.8, "alpha": 0.55},
                "before (commit 3ad2152)",
            ),
            (
                {"linestyle": ":", "linewidth": 0.8},
                r"fit $a + b \ln N$ ($N \geq 10^4$), this work",
            ),
        ],
    )
    fig.tight_layout(h_pad=0.4, w_pad=0.6, rect=(0, 0, 1, 0.94))
    save(fig, "fig_times")


def mech_ylim(ax, key: str, rows_all: list[list[dict]]) -> None:
    if key == "mem_anon_mib":
        ax.axhline(CAP_MIB, color=INK, linewidth=0.7, linestyle="-.")
        ax.set_ylim(0, CAP_MIB * 1.12)
        return
    vals = [r[key] for rows in rows_all for r in rows if r["n"] >= 30]
    ax.set_ylim(0, 1.15 * max(vals) if vals else 1.0)


def fig_mechanism(new: dict, old: dict) -> None:
    fig, axes = plt.subplots(len(MECH_PANELS), 3, figsize=(7.0, 4.6), sharex="col")
    for j, (d, n) in enumerate(RUNS):
        for i, (key, scale, label) in enumerate(MECH_PANELS):
            ax = axes[i][j]
            style(ax)
            for kind in KINDS:
                ax.plot(
                    col(new[(kind, d)], "n"),
                    col(new[(kind, d)], key, scale),
                    "-",
                    marker=KIND_MARK[kind],
                    color=KIND_COLOR[kind],
                    zorder=3,
                )
                plot_old(ax, old[(kind, d)], kind, key, scale)
            mech_ylim(
                ax, key, [new[(k, d)] for k in KINDS] + [old[(k, d)] for k in KINDS]
            )
            label_panel(ax, i, j, len(MECH_PANELS) - 1, f"D = {d}, N up to {n}", label)
    legend(
        fig,
        [
            (
                {"linestyle": "--", "linewidth": 0.8, "alpha": 0.55},
                "before (commit 3ad2152)",
            ),
            ({"linestyle": "-.", "linewidth": 0.7}, "200 MB memory cap"),
        ],
    )
    fig.tight_layout(h_pad=0.4, w_pad=0.6, rect=(0, 0, 1, 0.94))
    save(fig, "fig_mechanism")


def max_step(rows: list[dict], key: str) -> float:
    vals = [(r["n"], r[key]) for r in rows if r["n"] >= 1e3 and r[key] > 0]
    return max((b / a for (_, a), (_, b) in itertools.pairwise(vals)), default=math.nan)


def case_summary(rows: list[dict]) -> dict:
    out = {
        "last_n": rows[-1]["n"],
        "nrmse_last": rows[-1]["nrmse"],
        "mem_anon_max": max(col(rows, "mem_anon_mib")),
        "mem_peak_max": max(col(rows, "mem_peak_mib")),
        "add_cum_s": rows[-1]["add_cum_s"],
    }
    for key in (
        "add_store_amort_s",
        "add_amort_s",
        "post_s",
        "draw_s",
        "post_per_point_dev_read_ios",
        "add_io_kb",
    ):
        ns, ys = col(rows, "n"), col(rows, key)
        tn, ty = tail(rows, key)
        out[key] = {
            "last": ys[-1],
            "harness_lnN_err": shape_fit(ns, ys, ("lnN",)).rms_log,
            "harness_lin_err": shape_fit(ns, ys, ("N",)).rms_log,
            "max_step_ge1e3": max_step(rows, key),
            "ols_lnN": ols([math.log(n) for n in tn], ty) if len(tn) > 2 else None,
            "ols_N": ols(tn, ty) if len(tn) > 2 else None,
            "by_n": {f"{r['n']:.0e}": r[key] for r in rows},
        }
    return out


def summary(new: dict) -> dict:
    return {f"{k}-d{d}": case_summary(rows) for (k, d), rows in new.items() if rows}


def at_n(rows: list[dict], n: float, key: str) -> float:
    return next((r[key] for r in rows if r["n"] == n), math.nan)


def fit_cell(rows: list[dict], key: str) -> str:
    ns, ys = tail(rows, key)
    if len(ns) < 3:
        return "--"
    return f"{100 * ols([math.log(n) for n in ns], ys)[2]:.0f} / {100 * ols(ns, ys)[2]:.0f}"


def table_row(kind: str, d: int, rows: list[dict], before: list[dict]) -> str:
    last = rows[-1]
    n = last["n"]
    cells = [
        f"{d}",
        kind,
        f"$10^{{{round(math.log10(n))}}}$" if math.log10(n) % 1 == 0 else f"{n:.0e}",
        f"{last['post_s'] * 1e3:.0f}",
        f"{at_n(before, n, 'post_s') * 1e3:.0f}".replace("nan", "--"),
        f"{last['draw_s'] * 1e3:.0f}",
        f"{last['post_per_point_dev_read_ios']:.1f}",
        f"{last['add_store_amort_s'] * 1e6:.0f}",
        f"{max(col(rows, 'mem_anon_mib')):.0f}",
        f"{last['nrmse']:.3f}",
        fit_cell(rows, "post_s"),
        fit_cell(rows, "add_store_amort_s"),
    ]
    return " & ".join(cells) + r" \\"


def results_table(new: dict, old: dict) -> None:
    lines = [
        table_row(k, d, new[(k, d)], old[(k, d)])
        for d, _ in RUNS
        for k in KINDS
        if new[(k, d)]
    ]
    head = [
        r"\begin{tabular}{@{}rlrrrrrrrrcc@{}}",
        r"\toprule",
        r"$D$ & inputs & $N$ & post & before & draw & reads/pt & store add & mem & NRMSE & post fit & add fit \\",
        r"\midrule",
    ]
    (HERE / "tab_results.tex").write_text(
        "\n".join([*head, *lines, r"\bottomrule", r"\end{tabular}"]) + "\n"
    )


def tex_n(n: float) -> str:
    e = math.floor(math.log10(n) + 1e-9)
    m = round(n / 10**e)
    return f"10^{{{e}}}" if m == 1 else f"{m}\\times10^{{{e}}}"


def status_line(new: dict) -> None:
    parts = []
    for d, n in RUNS:
        for k in KINDS:
            rows = new[(k, d)]
            done = rows and rows[-1]["n"] >= float(n)
            got = f"to $N = {tex_n(rows[-1]['n'])}$" if rows else "not started"
            parts.append(
                f"$D = {d}$ \\texttt{{{k}}} {got}{' (complete)' if done else f' of ${n}$'.replace('1e', '10^')}"
            )
    (HERE / "status.tex").write_text("; ".join(parts) + ".\n")


def main() -> None:
    new, old = all_runs(HERE), all_runs(OLD)
    status_line(new)
    fig_times(new, old)
    fig_mechanism(new, old)
    (HERE / "summary.json").write_text(json.dumps(summary(new), indent=1))
    results_table(new, old)


if __name__ == "__main__":
    main()
