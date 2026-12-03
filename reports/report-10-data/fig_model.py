import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CH, F, SMALL_MAX = 1000, 8, 131072
INK, INK2 = "#0b0b0b", "#52514e"
BLUE, GREY, ORANGE = "#2a78d6", "#8a8985", "#eb6834"
PACE = 1 / 8


def sched(n, delay=0.0):
    s, e, k = (n // CH) * CH, 0, 1
    while CH * F**k <= n:
        size = CH * F**k
        m = sum(size for j in range(1, n // size + 1) if (j + delay) * size <= n)
        if size <= SMALL_MAX:
            s += m
        else:
            e += m
        k += 1
    return s / n, e / n


def cum_write(path):
    out, total, prev = {}, 0.0, 0
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        total += r["add_per_row_write_bytes"] * (r["n"] - prev)
        prev = r["n"]
        out[int(r["n"])] = total / r["n"]
    return out


def fit_model(fit_path):
    fit = cum_write(fit_path)
    ns = [n for n in fit if 1e4 <= n <= 1e7]
    a_mat = np.array([[1, *sched(n)] for n in ns])
    coef, *_ = np.linalg.lstsq(a_mat, np.array([fit[n] for n in ns]), rcond=None)
    print("fit a={:.0f} cs={:.0f} ce={:.0f}".format(*tuple(coef)))
    return coef


def plot_model(ax, coef, test):
    grid = sorted(
        {round(x) for x in np.logspace(4, 8, 400)} | {n for n in test if n >= 1e4}
    )
    pred = [coef @ np.array([1, *sched(n)]) for n in grid]
    paced = [coef @ np.array([1, *sched(n, PACE)]) for n in grid]
    ax.plot(
        grid,
        pred,
        "-",
        color=INK2,
        lw=0.7,
        alpha=0.6,
        label="model, instant merges (prediction)",
    )
    ax.plot(grid, paced, "-", color=INK, lw=1.0, label="model, paced merges (post hoc)")


def plot_measured(ax, coef, test, before_path):
    if before_path:
        before = cum_write(before_path)
        xs = [n for n in sorted(before) if n >= 1e4]
        ax.plot(
            xs,
            [before[n] for n in xs],
            "s--",
            color=GREY,
            ms=3,
            lw=1,
            label="before sampling fix",
        )
    xs = [n for n in sorted(test) if n >= 1e4]
    ax.plot(xs, [test[n] for n in xs], "o", color=BLUE, ms=4, label="measured (fixed)")
    for n in xs:
        if n > 1e7:
            p = coef @ np.array([1, *sched(n)])
            q = coef @ np.array([1, *sched(n, PACE)])
            print(f"N={n:.0e} instant={p:.0f} paced={q:.0f} measured={test[n]:.0f}")
    b1, b0 = np.polyfit(np.log(xs), [test[n] for n in xs], 1)
    print(
        f"a+b lnN fit: b={b1:.1f} B/row per e-fold = {b1 * np.log(10):.0f} per decade"
    )
    ax.plot(
        xs,
        [b0 + b1 * np.log(n) for n in xs],
        ":",
        color=INK2,
        lw=1.2,
        label="$a + b\\ln N$ (least squares)",
    )


def style(ax):
    ax.axvspan(1e7, 1.05e8, color=ORANGE, alpha=0.08, lw=0)
    ax.text(1.3e7, 40, "out of\nsample", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_ylim(0, 800)
    ax.set_xlabel("N (rows)", fontsize=8)
    ax.set_ylabel("cumulative write bytes / N", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.3, frameon=False, loc="upper left")


def main():
    out, fit_path, test_path = sys.argv[1:4]
    coef = fit_model(fit_path)
    test = cum_write(test_path)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    plot_model(ax, coef, test)
    plot_measured(ax, coef, test, sys.argv[4] if len(sys.argv) > 4 else None)
    style(ax)
    fig.tight_layout()
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=150)


if __name__ == "__main__":
    main()
