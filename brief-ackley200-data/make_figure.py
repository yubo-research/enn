import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from problems.ackley200 import paired, task
from scipy.stats import ttest_ind

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SHOWN = {
    "turbo": ("TuRBO", "#f47230", (0, (6, 1.5))),
    "enn": ("TuRBO-ENN", "#257de0", "-"),
    "random": ("Random arms", "#00b894", (0, (1.5, 1.2))),
}


def load_best(directory):
    curves = []
    for seed in range(task.NUM_REPS):
        with np.load(directory / f"rep_{seed:03d}" / "rounds.npz") as saved:
            x, y = saved["x"], saved["y"]
        if x.shape != (task.NUM_ROUNDS, task.NUM_ARMS, task.DIM):
            raise ValueError(f"{directory}, seed {seed}: shape {x.shape}")
        if not np.allclose(task.evaluate(x.reshape(-1, task.DIM)), y.ravel()):
            raise ValueError(f"{directory}, seed {seed}: y does not match x")
        curves.append(np.maximum.accumulate(y.max(axis=1)))
    return np.array(curves)


def mean_se(values):
    return values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(len(values))


def welch(first, second):
    interval = ttest_ind(first, second, equal_var=False).confidence_interval(0.95)
    return [first.mean() - second.mean(), interval.low, interval.high]


def summarize(best):
    enn, turbo = best["enn"], best["turbo"]
    matched = enn[:, -1].mean()
    difference = paired.paired_difference(best["enn_before"], enn)
    return {
        "final": {
            name: {
                "mean_se": [float(v[-1]) for v in mean_se(curves)],
                "range": [curves[:, -1].min(), curves[:, -1].max()],
            }
            for name, curves in best.items()
        },
        "mean_by_round": {
            name: {r: curves[:, r - 1].mean() for r in (1, 2, 10, 25, 50, 75, 100)}
            for name, curves in best.items()
        },
        "enn_minus_turbo": welch(enn[:, -1], turbo[:, -1]),
        "enn_minus_random": welch(enn[:, -1], best["random"][:, -1]),
        "enn_minus_enn_before_paired": [float(v[-1]) for v in difference],
        "turbo_round_reaching_enn_final": int(
            np.argmax(turbo.mean(axis=0) >= matched) + 1
        ),
    }


def draw(best):
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
    figure, axis = plt.subplots(figsize=(3.5, 3.1), layout="constrained")
    rounds = np.arange(1, task.NUM_ROUNDS + 1)
    for name, (label, color, dash) in SHOWN.items():
        mean, se = mean_se(best[name])
        axis.fill_between(rounds, mean - se, mean + se, color=color, alpha=0.45, lw=0)
        axis.plot(rounds, mean, color=color, ls=dash, lw=0.8)
        axis.annotate(
            f"{label}\n\N{MINUS SIGN}{-mean[-1]:.1f}",
            (rounds[-1], mean[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            annotation_clip=False,
        )
    axis.set_xlabel("Round (100 arms each)")
    axis.set_ylabel("y_best_so_far (higher is better)")
    axis.set_xlim(0, task.NUM_ROUNDS)
    axis.set_ylim(-14, -4)
    axis.grid(color="#e3e3e3", lw=0.5)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    for suffix in ("pdf", "png"):
        figure.savefig(HERE / f"fig_best.{suffix}", dpi=220)


def write_csv(best):
    lines = ["method,seed,round,y_best_so_far"]
    for name, curves in best.items():
        for seed, curve in enumerate(curves):
            lines += [f"{name},{seed},{r},{v:.6f}" for r, v in enumerate(curve, 1)]
    (HERE / "best_so_far.csv").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Check the runs, then write the figure and summary."
    )
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    args = parser.parse_args()
    paired.check_same_start(args.saved / "ackley200_ucb_fit", args.runs / "enn")
    best = {
        "enn": load_best(args.runs / "enn"),
        "turbo": load_best(args.saved / "ackley200_turbo_cpu"),
        "random": load_best(args.runs / "random"),
        "turbo_gpu": load_best(args.saved / "ackley200_turbo_gpu"),
        "enn_before": load_best(args.saved / "ackley200_ucb_fit"),
    }
    draw(best)
    write_csv(best)
    text = json.dumps(summarize(best), indent=1, default=float)
    (HERE / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
