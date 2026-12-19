import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ABL = HERE.parent / "report-ablations-data" / "rows"
BLUE, ORANGE, GREEN, GRAY = "#165fa7", "#c65313", "#00836a", "#555555"
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e4e4",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    }
)


def jl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def measured(d, variant="baseline"):
    return {
        r["n"]: r
        for r in jl(ABL / f"uniform-d{d}-s0" / f"{variant}.jsonl")
        if r["n"] >= 1000
    }


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200)


def comparison(ax, rows, d):
    data = measured(d)
    n = [r["n"] for r in rows]
    ax.errorbar(
        n,
        [r["recall"] for r in rows],
        yerr=[r["se"] for r in rows],
        color=BLUE,
        lw=1.6,
        capsize=2,
        label="model, full budget",
    )
    ax.plot(
        list(data),
        [r["recall"] for r in data.values()],
        "o",
        color=ORANGE,
        ms=4.5,
        mfc="white",
        mew=1.2,
        label="measured, full budget",
    )
    matched = [
        abs(data[r["n"]]["recall"] - r["recall"]) for r in rows if r["n"] in data
    ]
    print(
        d,
        "mean absolute error",
        sum(matched) / len(matched),
        "over",
        len(matched),
        "points",
    )
    ax.set_xscale("log")
    ax.set_xlabel("$N$ (rows)")
    ax.set_ylabel("Recall@10")


def fig_recall():
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.65))
    later = jl(HERE / "sweep_cube_d10.jsonl")
    rows = [
        r for r in jl(HERE / "sweep_cube_d10_part.jsonl") if r["n"] < later[0]["n"]
    ] + later
    comparison(left, rows, 10)
    left.plot(
        [r["n"] for r in rows],
        [r["home"] for r in rows],
        "--",
        color=GREEN,
        label="model, no large-run extras",
    )
    data = measured(10, "no_extra_leaves")
    left.plot(
        list(data),
        [r["recall"] for r in data.values()],
        "D",
        color=ORANGE,
        ms=3.5,
        label="measured, no large-run extras",
    )
    left.set(xlim=(600, 2e12), ylim=(0, 1.04), title="(a)  $D=10$")
    left.legend(fontsize=6.4, loc="upper right")
    rows = jl(HERE / "finite.jsonl")
    comparison(right, rows, 100)
    right.plot(
        [r["n"] for r in rows],
        [r["home"] for r in rows],
        "--",
        color=GREEN,
        label="model, home only",
    )
    xs = [1e4, 1e8]
    right.plot(
        xs,
        [0.16 * (v / 1e4) ** -0.65 for v in xs],
        ":",
        color=GRAY,
        lw=1.3,
        label=r"$0.16\,(N/10^4)^{-0.65}$",
    )
    right.set(yscale="log", xlim=(600, 1.6e8), title="(b)  $D=100$")
    right.legend(fontsize=6.5, loc="upper right")
    save(fig, "fig_recall")


def fig_phase():
    phase = jl(HERE / "checks.jsonl")[0]
    fig, ax = plt.subplots(figsize=(3.35, 1.95))
    ax.errorbar(
        range(10), phase["mean"], yerr=phase["se"], fmt="o", ms=4, capsize=2, color=BLUE
    )
    ax.set_xticks(range(10), phase["residues"])
    ax.set(
        xlabel="Depth modulo 10, in steps of three levels",
        ylabel="Home recall@10",
        ylim=(0.12, 0.15),
    )
    save(fig, "fig_phase")


if __name__ == "__main__":
    fig_recall()
    fig_phase()
