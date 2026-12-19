from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LSM_DIR = ROOT / "report-lnn-six-fixed-data"
DISKANN_DIR = HERE / "diskann"
LSM_NW_DIR = HERE / "lsm_noweight"

RUNS = ((10, "1e9"), (100, "1e8"), (1000, "1e7"))
KINDS = ("uniform", "optimizer")
STORES = {
    "lsm": ("LSM (metric learning on)", "#257de0"),
    "lsm_nw": ("LSM (metric learning off)", "#7fb2ea"),
    "diskann": ("DiskANN (metric learning off)", "#e0602a"),
}
KIND_STYLE = {"uniform": ("o", "-"), "optimizer": ("s", "--")}
TIME_ROWS = (
    ("add_cum_s", 1 / 3600, "time to add N rows\n(hours)"),
    ("add_store_amort_s", 1e3, "add, amortized\n(ms / row)"),
    ("post_s", 1.0, "cold posterior\n(s / 1000 points)"),
    ("draw_s", 1.0, "cold draw\n(s / 1000 points)"),
)
QUALITY_ROWS = (
    ("nrmse", 1.0, "NRMSE\n(lower is better)"),
    ("loglik", 1.0, "log-likelihood / point\n(higher is better)"),
)

plt.rcParams.update(
    {
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.4,
        "legend.fontsize": 6.4,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 2.8,
        "pdf.fonttype": 42,
    }
)


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return sorted(rows, key=lambda r: r["n"])


def all_runs() -> dict:
    out = {}
    for d, n in RUNS:
        for k in KINDS:
            out[("lsm", k, d)] = load(LSM_DIR / f"{k}-d{d}-{n}.jsonl")
            out[("diskann", k, d)] = load(DISKANN_DIR / f"{k}-d{d}-{n}.jsonl")
            out[("lsm_nw", k, d)] = load(LSM_NW_DIR / f"{k}-d{d}.jsonl")
    return out


QUALITY_MIN_N = 100.0


def series(rows: list[dict], key: str, scale: float) -> tuple[list[float], list[float]]:
    min_n = QUALITY_MIN_N if key in ("nrmse", "loglik") else 0.0
    xs, ys = [], []
    for r in rows:
        if r["n"] < min_n:
            continue
        v = r.get(key)
        if v is None or not math.isfinite(v):
            continue
        xs.append(r["n"])
        ys.append(v * scale)
    return xs, ys


def style_axis(ax, x_max: float, key: str) -> None:
    ax.set_xscale("log")
    x_min = QUALITY_MIN_N if key in ("nrmse", "loglik") else 1.0
    ax.set_xlim(x_min * 0.7, x_max * 1.5)
    ax.grid(True, color="#dddddd", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)


def plot_cell(ax, runs: dict, cell: tuple, stores, ylim_from) -> float:
    d, key, scale = cell
    top = 0.0
    for store in stores:
        name, color = STORES[store]
        for k in KINDS:
            xs, ys = series(runs[(store, k, d)], key, scale)
            if not xs:
                continue
            mark, ls = KIND_STYLE[k]
            ax.plot(xs, ys, ls, marker=mark, color=color, label=f"{name}, {k}")
            if ylim_from is None or store in ylim_from:
                top = max(top, max(ys))
    return top


def set_ylim(ax, key: str, top: float, ylim_from) -> None:
    if ylim_from is not None and top > 0:
        ax.set_ylim(0, top * 1.08)
    elif key != "loglik":
        ax.set_ylim(bottom=0)


def label_cell(ax, pos: tuple, title: str, label: str) -> None:
    row, col, last_row = pos
    if row == 0:
        ax.set_title(title)
    if col == 0:
        ax.set_ylabel(label)
    if row == last_row:
        ax.set_xlabel("N (rows stored)")


def store_rank(lab: str) -> int:
    return next(i for i, s in enumerate(STORES) if lab.startswith(STORES[s][0]))


def add_legend(fig, axes) -> None:
    seen = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    labels = sorted(seen, key=lambda lab: (store_rank(lab), lab))
    handles = [seen[lab] for lab in labels]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )


def draw_grid(runs: dict, rows_spec, stores, fname: str, ylim_from=None) -> None:
    fig, axes = plt.subplots(
        len(rows_spec), 3, figsize=(7.0, 1.55 * len(rows_spec) + 0.5), squeeze=False
    )
    for col, (d, n) in enumerate(RUNS):
        for row, (key, scale, label) in enumerate(rows_spec):
            ax = axes[row][col]
            top = plot_cell(ax, runs, (d, key, scale), stores, ylim_from)
            style_axis(ax, float(n), key)
            set_ylim(ax, key, top, ylim_from)
            label_cell(
                ax, (row, col, len(rows_spec) - 1), f"D = {d} (target N = {n})", label
            )
    add_legend(fig, axes)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / fname, bbox_inches="tight")
    fig.savefig(HERE / fname.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def at_n(rows: list[dict], n: float) -> dict | None:
    for r in rows:
        if r["n"] == n:
            return r
    return None


def summary(runs: dict) -> dict:
    out = {}
    for d, n in RUNS:
        for k in KINDS:
            dk, lsm, lnw = (
                runs[("diskann", k, d)],
                runs[("lsm", k, d)],
                runs[("lsm_nw", k, d)],
            )
            if not dk:
                continue
            last = dk[-1]
            n_last = last["n"]
            base, base_nw = at_n(lsm, n_last), at_n(lnw, n_last)
            entry = {
                "diskann_last_n": n_last,
                "diskann_mem_peak_mib_max": max(r["mem_peak_mib"] for r in dk),
                "diskann_mem_anon_mib_max": max(r["mem_anon_mib"] for r in dk),
                "lsm_last_n": lsm[-1]["n"] if lsm else None,
            }
            for key in ("add_store_amort_s", "post_s", "draw_s", "nrmse", "loglik"):
                entry[f"diskann_{key}"] = last.get(key)
                entry[f"lsm_{key}"] = base.get(key) if base else None
                entry[f"lsm_nw_{key}"] = base_nw.get(key) if base_nw else None
            out[f"{k}-d{d}"] = entry
    return out


def fmt(v, scale: float = 1.0, nd: int = 3) -> str:
    if v is None:
        return "--"
    x = v * scale
    return f"{x:.0f}" if abs(x) >= 10 ** (nd - 1) else f"{x:.{nd}g}"


def fmt_n(n: float) -> str:
    e = round(math.log10(n))
    m = n / 10**e
    return f"$10^{{{e}}}$" if abs(m - 1) < 1e-9 else f"${m:.0f}\\times10^{{{e}}}$"


def table(summ: dict) -> str:
    lines = [
        r"\begin{tabular}{@{}lr rr rr rrr@{}}",
        r"\toprule",
        (
            r" & & \multicolumn{2}{c}{add (ms/row)} & \multicolumn{2}{c}{post (s/1000)}"
            r" & \multicolumn{3}{c}{NRMSE} \\"
        ),
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-9}",
        r"case & $N_\text{max}$ & DA & LSM & DA & LSM & DA & LSM & LSM$_0$ \\",
        r"\midrule",
    ]
    for d, _ in RUNS:
        for k in KINDS:
            e = summ.get(f"{k}-d{d}")
            if e is None:
                continue
            lines.append(
                f"{k[:3]} {d} & {fmt_n(e['diskann_last_n'])}"
                f" & {fmt(e['diskann_add_store_amort_s'], 1e3, 2)} & {fmt(e['lsm_add_store_amort_s'], 1e3, 2)}"
                f" & {fmt(e['diskann_post_s'], 1, 2)} & {fmt(e['lsm_post_s'], 1, 2)}"
                f" & {fmt(e['diskann_nrmse'], 1, 2)} & {fmt(e['lsm_nrmse'], 1, 2)} & {fmt(e['lsm_nw_nrmse'], 1, 2)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    runs = all_runs()
    draw_grid(runs, TIME_ROWS, ("lsm", "diskann"), "fig_times.pdf")
    draw_grid(
        runs,
        TIME_ROWS,
        ("lsm", "diskann"),
        "fig_times_lsmscale.pdf",
        ylim_from=("lsm",),
    )
    draw_grid(runs, QUALITY_ROWS, ("lsm", "lsm_nw", "diskann"), "fig_quality.pdf")
    summ = summary(runs)
    (HERE / "summary.json").write_text(json.dumps(summ, indent=1))
    (HERE / "tab_results.tex").write_text(table(summ))


if __name__ == "__main__":
    main()
