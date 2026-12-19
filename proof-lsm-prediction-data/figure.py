import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
rows = [
    json.loads(line) for line in (root / "measurements.jsonl").read_text().splitlines()
]
plt.rcParams.update(
    {
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
    }
)
fig, axes = plt.subplots(
    1, 3, figsize=(7.05, 1.92), layout="constrained", gridspec_kw={"wspace": 0.17}
)
for ax, d in zip(axes, [2, 10, 100], strict=True):
    for off, n, marker, color in [
        (0.13, 10000, "o", "#126480"),
        (-0.13, 100000, "s", "#be4c0c"),
    ]:
        sample = [r for r in rows if r["d"] == d and r["n"] == n]
        assert [(r["query"], r["method"]) for r in sample] == [
            (i, method) for i in range(300) for method in ["rust", "w10", "w100"]
        ]
        errors = np.array([r["error"] for r in sample]).reshape(300, 3)
        values = np.column_stack(([r["exact_error"] for r in sample[::3]], errors))
        paired = errors[:, 2] - errors[:, 0]
        print(
            d, n, values.mean(axis=0), paired.mean(), paired.std(ddof=1) / np.sqrt(300)
        )
        ax.errorbar(
            values.mean(axis=0),
            np.arange(3, -1, -1) + off,
            xerr=1.96 * values.std(axis=0, ddof=1) / np.sqrt(300),
            fmt=marker,
            color=color,
            capsize=2.3,
            ms=4,
            lw=1.1,
        )
    ax.set_title(f"$D={d}$", loc="left", fontsize=10)
    ax.set_yticks(
        range(3, -1, -1), ["Exact", "Rust", "W10", "W100"] if d == 2 else [""] * 4
    )
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, 3.55)
    ax.set_xlim(left=0 if d < 100 else 0.14)
    ax.set_axisbelow(True)
    ax.grid(axis="both", color="#e1e6ea", lw=0.65)
    ax.locator_params(axis="x", nbins=4)
fig.savefig(root / "errors.pdf")
