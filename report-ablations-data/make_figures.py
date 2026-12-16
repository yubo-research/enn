import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROWS = HERE / "rows"
E2E = HERE / "rows_e2e"

GROUPS = [
    ("Exact-scan cutoff", ["scan_always", "scan_never"]),
    ("Leaf budget", ["exhaustive", "no_extra_leaves", "small_budget_1"]),
    ("Leaf format", ["no_rescore", "f64_leaf_io", "no_inline_y"]),
    ("Routing and I/O", ["no_blocks", "no_dedup", "no_prefetch", "no_index_cache"]),
    ("Merging", ["blocking_compaction", "no_dyadic", "no_compaction"]),
    (
        "LSM shape",
        ["fan_in_3", "fan_in_30", "disk_merge_10", "no_ram_runs", "l0_cap_3"],
    ),
]
LABEL = {
    "baseline": "baseline (HEAD)",
    "scan_always": "exact scan at every N",
    "scan_always_nocap": "exact scan, no memory cap",
    "scan_never": "index at every N",
    "exhaustive": "no leaf budget (exhaustive)",
    "exhaustive_default": "no leaf budget (exhaustive)",
    "no_extra_leaves": "no +3 large-run leaves",
    "small_budget_1": "1 leaf per small run (not 2)",
    "no_rescore": "no exact f64 rescore",
    "f64_leaf_io": "f64-size leaves (I/O of no quantization)",
    "no_inline_y": "no inline y in leaves",
    "no_blocks": "no blocked internal nodes",
    "no_dedup": "no batch leaf dedup",
    "no_prefetch": "no leaf prefetch",
    "no_index_cache": "no 32 MiB index cache",
    "blocking_compaction": "blocking (not incremental) merges",
    "no_dyadic": "no dyadic grid / streaming merge",
    "no_compaction": "no merges at all",
    "fan_in_3": "fan-in 3 (not 8)",
    "fan_in_30": "fan-in 30 (not 8)",
    "disk_merge_10": "10 disk runs per level (not 2)",
    "no_ram_runs": "no RAM runs (all runs on disk)",
    "l0_cap_3": "L0 buffer 3 rows (not 64)",
}
CFGS = [
    ("uniform-d10-s0", "D=10 uniform"),
    ("trajectory-d10-s0", "D=10 trajectory"),
    ("uniform-d100-s0", "D=100 uniform"),
]
RECALL_TOL = 0.03
NRMSE_TOL = 0.005
KERR_TOL = 1.0
RATIO_LO, RATIO_HI = 0.8, 1.25
LAT_LO, LAT_HI = 1 / 3, 3.0


def load(cfg, variant):
    p = ROWS / cfg / f"{variant}.jsonl"
    if not p.exists():
        return []
    return [
        json.loads(line) for line in p.read_text().splitlines() if line.startswith("{")
    ]


def at_n(rows, n):
    for r in rows:
        if int(r["n"]) == int(n):
            return r
    return None


def metrics(r):
    return {
        "recall": r["recall"],
        "kerr": 100 * r["kth_dist_err"],
        "cold_ms": 1e3 * r["cold_query_ms"],
        "read_kb": r["cold_read_bytes_per_q"] / 1024,
        "add_us": 1e6 * r["add_amort_s"],
        "add_max_ms": 1e3 * r["add_max_s"],
        "wb_add": r["write_bytes_per_add"],
        "index_mb": r["index_bytes"] / 2**20,
    }


def compare(cfg, variant):
    base = load(cfg, "baseline")
    rows = load(cfg, variant)
    if not rows or not base:
        return None
    last = rows[-1]
    b = at_n(base, last["n"])
    if b is None:
        return None
    mb, mv = metrics(b), metrics(last)
    mb["add_max_ms"] = worst_add(base, last["n"])
    mv["add_max_ms"] = worst_add(rows, last["n"])
    return int(last["n"]), mb, mv


WORST_ADD_NMAX = 1e12


def worst_add(rows, n_last):
    cap = min(WORST_ADD_NMAX, n_last)
    return 1e3 * max(r["add_max_s"] for r in rows if r["n"] <= cap)


def fmt_n(n):
    e = len(str(n)) - 1
    m = n // 10**e
    return f"$10^{{{e}}}$" if m == 1 else f"${m}{{\\cdot}}10^{{{e}}}$"


def shade(txt, worse, better):
    if worse:
        return f"\\cellcolor{{bad}}{txt}"
    if better:
        return f"\\cellcolor{{good}}{txt}"
    return txt


def ratio_text(ratio):
    if ratio == float("inf"):
        return "--"
    return (f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.2g}") + "$\\times$"


def cell(name, b, v):
    if name == "recall":
        return shade(f"{v:.2f}", v - b <= -RECALL_TOL, v - b >= RECALL_TOL)
    if name == "kerr":
        txt = f"{abs(v):.1f}" if abs(v) < 0.05 else f"{v:.1f}"
        return shade(txt, v - b >= KERR_TOL, b - v >= KERR_TOL)
    ratio = v / b if b > 0 else (1.0 if v == 0 else float("inf"))
    lo, hi = (LAT_LO, LAT_HI) if name == "add_max_ms" else (RATIO_LO, RATIO_HI)
    return shade(ratio_text(ratio), ratio >= hi, ratio <= lo)


COLS = [
    "recall",
    "kerr",
    "cold_ms",
    "read_kb",
    "add_us",
    "add_max_ms",
    "wb_add",
    "index_mb",
]


def table(cfg, path):
    base = load(cfg, "baseline")
    nmax = int(base[-1]["n"])
    bm = metrics(base[-1])
    bm["add_max_ms"] = worst_add(base, nmax)
    lines = []
    lines.append(
        f"\\textbf{{baseline}} & {fmt_n(nmax)} & {bm['recall']:.2f} & {bm['kerr']:.1f} & {bm['cold_ms']:.0f}\\,$\\mu$s & "
        f"{bm['read_kb']:.0f}\\,KiB & {bm['add_us']:.1f}\\,$\\mu$s & {bm['add_max_ms']:.0f}\\,ms & "
        f"{bm['wb_add']:.0f}\\,B & {bm['index_mb']:.0f}\\,MiB \\\\"
    )
    for title, vs in GROUPS:
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for v in vs:
            c = compare(cfg, v)
            if c is None:
                lines.append(f"{LABEL[v]} & \\multicolumn{{9}}{{l}}{{not run}} \\\\")
                continue
            n, b, m = c
            cells = [cell(k, b[k], m[k]) for k in COLS]
            lines.append(f"{LABEL[v]} & {fmt_n(n)} & " + " & ".join(cells) + " \\\\")
    path.write_text("\n".join(lines) + "\n")


CROSS_COLS = ["recall", "kerr", "cold_ms", "add_us"]


def cross_cells(cfg, v):
    c = compare(cfg, v)
    if c is None:
        return ["\\multicolumn{4}{c}{--}"]
    n, b, m = c
    part = [cell(k, b[k], m[k]) for k in CROSS_COLS]
    if n < load(cfg, "baseline")[-1]["n"]:
        part[0] = part[0] + "$^{\\dagger}$"
    return part


def cross_base(cfg):
    rows = load(cfg, "baseline")
    if not rows:
        return ["\\multicolumn{4}{c}{--}"]
    bm = metrics(rows[-1])
    return [
        f"{bm['recall']:.2f}",
        f"{bm['kerr']:.1f}",
        f"{bm['cold_ms']:.0f}\\,$\\mu$s",
        f"{bm['add_us']:.1f}\\,$\\mu$s",
    ]


def cross_table(path):
    lines = [
        "\\textbf{baseline} & "
        + " & ".join(c for cfg, _ in CFGS for c in cross_base(cfg))
        + " \\\\"
    ]
    for title, vs in GROUPS:
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{13}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for v in vs:
            cells = [c for cfg, _ in CFGS for c in cross_cells(cfg, v)]
            lines.append(f"{LABEL[v]} & " + " & ".join(cells) + " \\\\")
    path.write_text("\n".join(lines) + "\n")


E2E_VARS = [
    "exhaustive_default",
    "no_extra_leaves",
    "small_budget_1",
    "no_rescore",
    "f64_leaf_io",
    "no_inline_y",
    "no_dedup",
    "blocking_compaction",
]
E2E_N = (1e4, 1e5, 1e6)
E2E_TIMES = ("post_s", "draw_s", "add_amort_s")
SHORT = {
    "exhaustive_default": "no leaf budget",
    "no_extra_leaves": "no +3 large leaves",
    "small_budget_1": "1 leaf/small run",
    "no_rescore": "no rescore",
    "f64_leaf_io": "f64-size leaves",
    "no_inline_y": "no inline $y$",
    "no_dedup": "no dedup",
    "blocking_compaction": "blocking merges",
}


def load_e2e(pat, v):
    p = E2E / f"{pat}-d10-1e6" / v / "rows.jsonl"
    if not p.exists():
        return {}
    rows = [
        json.loads(line) for line in p.read_text().splitlines() if line.startswith("{")
    ]
    return {int(r["n"]): r for r in rows}


def nrmse_cell(val, base_val, is_base):
    txt = f"{val:.3f}"
    if is_base:
        return txt
    return shade(txt, val - base_val >= NRMSE_TOL, base_val - val >= NRMSE_TOL)


def e2e_row(v, rows, base):
    cells = [
        nrmse_cell(rows[int(n)]["nrmse"], base[int(n)]["nrmse"], v == "baseline")
        for n in E2E_N
    ]
    r, b = rows[1000000], base[1000000]
    if v == "baseline":
        cells += [
            f"{1e3 * r['post_s']:.0f}\\,ms",
            f"{1e3 * r['draw_s']:.0f}\\,ms",
            f"{1e6 * r['add_amort_s']:.1f}\\,$\\mu$s",
        ]
    else:
        ratios = [r[k] / b[k] for k in E2E_TIMES]
        cells += [shade(ratio_text(x), x >= RATIO_HI, x <= RATIO_LO) for x in ratios]
    name = "\\textbf{baseline}" if v == "baseline" else SHORT[v]
    return f"{name} & " + " & ".join(cells) + " \\\\"


def e2e_block(pat):
    base = load_e2e(pat, "baseline")
    if 1000000 not in base:
        return []
    lines = [
        "\\midrule",
        f"\\multicolumn{{7}}{{l}}{{\\textit{{{pat} rows, $D = 10$}}}} \\\\",
    ]
    for v in ["baseline", *E2E_VARS]:
        rows = load_e2e(pat, v)
        if 1000000 in rows:
            lines.append(e2e_row(v, rows, base))
    return lines


def e2e_table(path):
    lines = e2e_block("uniform") + e2e_block("optimizer")
    path.write_text("\n".join(lines) + "\n")


def series_value(r, key):
    if key == "leaf":
        return r["leaf_reads_per_q"]
    if key == "cold_us":
        return 1e3 * r["cold_query_ms"]
    if key == "cold_ms_q":
        return r["cold_query_ms"]
    return metrics(r)[key]


def series(cfg, variant, key):
    rows = [r for r in load(cfg, variant) if r["n"] >= 1e3]
    return [r["n"] for r in rows], [series_value(r, key) for r in rows]


PALETTE = ["#c0504d", "#1f77b4", "#e69f00", "#009e73", "#cc79a7"]
FIXED = {
    "exhaustive": "#c0504d",
    "no_extra_leaves": "#1f77b4",
    "no_compaction": "#009e73",
    "scan_always_nocap": "#e69f00",
}


def panel(ax, cfg, key, variants, title, ylim=None):
    for i, v in enumerate(["baseline", *variants]):
        x, y = series(cfg, v, key)
        if not x:
            continue
        if v == "baseline":
            ax.plot(
                x,
                y,
                "-",
                color="#1f1f1f",
                lw=2.0,
                marker="o",
                ms=2.5,
                label=LABEL[v],
                zorder=5,
            )
        else:
            color = FIXED.get(v, PALETTE[(i - 1) % len(PALETTE)])
            ax.plot(x, y, "--", color=color, lw=1.3, marker="o", ms=2.3, label=LABEL[v])
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=8.3)
    ax.tick_params(labelsize=7.3)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.3, frameon=False, loc="best")


def budget_figure(cfg, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    panel(
        axes[0],
        cfg,
        "cold_ms_q",
        ["exhaustive", "no_compaction", "scan_always_nocap"],
        "(a) cold query time\n(ms per query; lower is better)",
    )
    panel(
        axes[1],
        cfg,
        "leaf",
        ["exhaustive", "no_extra_leaves"],
        "(b) leaf reads per query\n(lower is better)",
    )
    panel(
        axes[2],
        cfg,
        "recall",
        ["exhaustive", "no_extra_leaves"],
        "(c) recall@10\n(higher is better)",
        ylim=(0, 1.05),
    )
    axes[0].set_ylim(0, 13)
    nx, ny = series(cfg, "scan_always_nocap", "cold_ms_q")
    if nx and ny[-1] > 13:
        axes[0].annotate(
            f"exact scan:\n{ny[-1]:.0f} ms\nat N = 10$^7$",
            xy=(1.6e6, 12.8),
            xytext=(1.6e7, 1.5),
            ha="right",
            fontsize=6.3,
            color=FIXED["scan_always_nocap"],
            arrowprops={
                "arrowstyle": "->",
                "color": FIXED["scan_always_nocap"],
                "lw": 0.8,
            },
        )
    axes[0].legend(fontsize=6.0, frameon=False, loc="upper left")
    axes[1].legend(fontsize=6.0, frameon=False, loc="upper left")
    axes[2].legend(fontsize=6.0, frameon=False, loc="lower left")
    for ax in axes:
        ax.set_xlabel("N, rows in store (log scale)", fontsize=7.3)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out)
    plt.close(fig)


GRID = [
    (
        "cold_us",
        "(a) cold query time\n($\\mu$s per query; lower is better)",
        ["no_prefetch", "no_inline_y", "no_blocks"],
        None,
        "upper left",
    ),
    (
        "recall",
        "(b) recall@10\n(higher is better)",
        ["small_budget_1", "l0_cap_3", "fan_in_3", "disk_merge_10"],
        (0, 1.05),
        "lower left",
    ),
    (
        "read_kb",
        "(c) bytes read per cold query\n(KiB; lower is better)",
        ["f64_leaf_io", "no_inline_y", "no_dedup"],
        None,
        "upper left",
    ),
    (
        "add_us",
        "(d) amortized add time\n($\\mu$s; lower is better)",
        ["no_dyadic", "fan_in_30", "no_ram_runs", "blocking_compaction"],
        (0, 21),
        "upper left",
    ),
    (
        "add_max_ms",
        "(e) worst add since previous N\n(ms; lower is better)",
        ["blocking_compaction"],
        None,
        "upper left",
    ),
    (
        "wb_add",
        "(f) bytes written per add\n(lower is better)",
        ["fan_in_3", "fan_in_30", "disk_merge_10", "no_ram_runs"],
        (0, 5600),
        "upper left",
    ),
]


def grid_figure(cfg, out):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.0))
    for ax, (key, title, vs, ylim, loc) in zip(axes.flat, GRID):
        panel(ax, cfg, key, vs, title, ylim)
        ax.legend(fontsize=6.0, frameon=False, loc=loc)
    for ax in axes[1]:
        ax.set_xlabel("N, rows in store (log scale)", fontsize=7.5)
    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.6)
    fig.savefig(out)
    plt.close(fig)


def summary_json():
    out = {}
    for cfg, _ in CFGS:
        variants = [
            "baseline",
            *[v for _, vs in GROUPS for v in vs],
            "scan_always_nocap",
        ]
        last = {v: load(cfg, v) for v in variants}
        out[cfg] = {
            v: {"n_last": rows[-1]["n"], **metrics(rows[-1])}
            for v, rows in last.items()
            if rows
        }
    (HERE / "summary.json").write_text(json.dumps(out, indent=1))


def main():
    for cfg, _ in CFGS:
        if load(cfg, "baseline"):
            table(cfg, HERE / f"tab_{cfg}.tex")
    summary_json()
    cross_table(HERE / "tab_cross.tex")
    e2e_table(HERE / "tab_e2e.tex")
    budget_figure("uniform-d10-s0", HERE / "fig_budget.pdf")
    grid_figure("uniform-d10-s0", HERE / "fig_grid.pdf")


if __name__ == "__main__":
    main()
