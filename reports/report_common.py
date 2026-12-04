import json
from pathlib import Path


def jsonl_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("{")
    ]


def rows_by_n(path, nmin=1e5):
    return {int(r["n"]): r for r in jsonl_rows(path) if r["n"] >= nmin}


def plot_rows(ax, rows, fn, *, color, label, style="-", marker="o"):
    if not rows:
        return
    ax.plot(
        [r["n"] for r in rows],
        [fn(r) for r in rows],
        linestyle=style,
        color=color,
        marker=marker,
        label=label,
    )


def shared_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
