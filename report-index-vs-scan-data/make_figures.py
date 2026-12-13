import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = {"scan": "#257de0", "index": "#f47230"}
MK = {"scan": "o", "index": "s"}
LABEL = {"scan": "exact scan", "index": "LSM index"}
THR = 5120
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "lines.markersize": 4,
    }
)


def load(pattern):
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, pattern))):
        with open(p) as f:
            rows += [json.loads(line) for line in f]
    return rows


def by_n(rows, key, agg=np.mean):
    ns = sorted({r["n"] for r in rows})
    vals = [[r[key] for r in rows if r["n"] == n] for n in ns]
    m = np.array([agg(v) for v in vals])
    se = np.array(
        [np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0 for v in vals]
    )
    return np.array(ns), m, se, [len(v) for v in vals]


def thr_line(ax):
    ax.axvline(THR, color="#9c9c9c", lw=0.8, ls=":")


def fig_time(rows):
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, kind, title in zip(axs, ("post", "draw"), ("posterior", "function draw")):
        for p in ("scan", "index"):
            for mode, ls, fill in (("cold", "-", True), ("warm", "--", False)):
                key = f"{p}_cold_{kind}_s" if mode == "cold" else f"{p}_warm_{kind}_s"
                n, m, _, _ = by_n(rows, key, np.median)
                ax.plot(
                    n,
                    1e3 * m,
                    ls=ls,
                    color=C[p],
                    marker=MK[p],
                    mfc=C[p] if fill else "white",
                    label=f"{LABEL[p]}, {mode}",
                )
        thr_line(ax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("N (rows)")
    axs[0].set_ylabel("ms per call (1,000 queries)")
    axs[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(
        os.path.join(HERE, "fig_time.pdf"), bbox_inches="tight", pad_inches=0.02
    )


def paired(rows, s, met):
    ns = sorted({r["n"] for r in rows})
    if met == "nrmse":
        f = lambda r: 100 * (r[f"index_{s}_nrmse"] / r[f"scan_{s}_nrmse"] - 1)
    else:
        f = lambda r: r[f"diff_{s}_ll_mean"]
    vals = [[f(r) for r in rows if r["n"] == n] for n in ns]
    se = [np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0 for v in vals]
    return np.array(ns), np.array([np.mean(v) for v in vals]), np.array(se)


def fig_quality(rows, name):
    fig, axs = plt.subplots(3, 2, figsize=(3.4, 3.6), sharex=True)
    for j, s in enumerate(("heldout", "shifted")):
        ax = axs[0, j]
        for p in ("scan", "index"):
            n, m, _, _ = by_n(rows, f"{p}_{s}_nrmse")
            ax.plot(n, m, color=C[p], marker=MK[p], label=LABEL[p])
        ax.set_title(
            {"heldout": "held-out test set", "shifted": "shifted test set"}[s],
            fontsize=8,
        )
        for i, met in ((1, "nrmse"), (2, "loglik")):
            ax = axs[i, j]
            n, m, se = paired(rows, s, met)
            ax.axhline(0, color="#666666", lw=0.8)
            ax.errorbar(n, m, yerr=se, color=C["index"], marker=MK["index"], capsize=2)
        axs[2, j].set_xlabel("N (rows)")
        for i in range(3):
            thr_line(axs[i, j])
            axs[i, j].set_xscale("log")
    axs[0, 0].set_ylabel("NRMSE")
    axs[1, 0].set_ylabel("index NRMSE\nexcess (%)")
    axs[2, 0].set_ylabel("$\\Delta$ log-lik.\n(index $-$ scan)")
    axs[0, 0].legend(fontsize=6)
    fig.align_ylabels(axs[:, 0])
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight", pad_inches=0.02)


def fig_recall(rows):
    fig, ax = plt.subplots(figsize=(3.4, 1.3))
    for s, ls in (("heldout", "-"), ("shifted", "--")):
        n, m, se, _ = by_n(rows, f"recall_{s}")
        ax.errorbar(
            n,
            m,
            yerr=se,
            color=C["index"],
            ls=ls,
            marker=MK["index"],
            mfc=C["index"] if s == "heldout" else "white",
            capsize=2,
            label={"heldout": "held-out queries", "shifted": "shifted queries"}[s],
        )
    thr_line(ax)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("N (rows)")
    ax.set_ylabel("index recall@10")
    ax.legend(fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(
        os.path.join(HERE, "fig_recall.pdf"), bbox_inches="tight", pad_inches=0.02
    )


def diff_table(rows, tag):
    out = []
    for n in sorted({r["n"] for r in rows}):
        rs = [r for r in rows if r["n"] == n]
        cells = [f"{n:.0e}".replace("e+0", "e")]
        for s in ("heldout", "shifted"):
            rel = np.mean(
                [r[f"index_{s}_nrmse"] / r[f"scan_{s}_nrmse"] - 1 for r in rs]
            )
            dv = [r[f"diff_{s}_ll_mean"] for r in rs]
            d, se = np.mean(dv), np.std(dv, ddof=1) / np.sqrt(len(dv))
            cells += [f"{100 * rel:+.0f}\\%", f"{d:+.2f} $\\pm$ {se:.2f}"]
        out.append(" & ".join(cells) + r" \\")
    with open(os.path.join(HERE, f"table_{tag}.tex"), "w") as f:
        f.write("\n".join(out) + "\n")


def time_table(rows):
    out = []
    for n in sorted({r["n"] for r in rows}):
        rs = [r for r in rows if r["n"] == n]

        def med(k, rs=rs):
            return 1e3 * np.median([r[k] for r in rs])

        cells = [f"{n:.0e}".replace("e+0", "e")]
        for p in ("scan", "index"):
            cells += [
                f"{med(f'{p}_warm_post_s'):.3g}",
                f"{med(f'{p}_cold_post_s'):.3g}",
            ]
        cells.append(f"{med('scan_cold_post_s') / med('index_cold_post_s'):.3g}")
        out.append(" & ".join(cells) + r" \\")
    with open(os.path.join(HERE, "table_time.tex"), "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    ec2 = load("gb_d10_s?.jsonl")
    refit = load("refit_s*.jsonl")
    fig_time(ec2)
    fig_quality(ec2, "fig_quality.pdf")
    fig_recall(ec2)
    diff_table(ec2, "shared")
    time_table(ec2)
    if refit:
        fig_quality(refit, "fig_quality_refit.pdf")
        diff_table(refit, "refit")
