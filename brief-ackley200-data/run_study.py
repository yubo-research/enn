import argparse
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from problems.ackley200 import provenance, task, trial


def last_fit(store):
    (path,) = Path(store).rglob("optimizer_state.json")
    surrogate = json.loads(path.read_text())["surrogate"]
    fitted = (surrogate.get("fit_schedule") or {}).get("fitted")
    metric = json.loads((Path(store) / "metric_state.json").read_text())
    params = surrogate.get("params") or {}
    scales = [
        struct.unpack("<d", struct.pack("<Q", params[f"{name}_variance_scale"]))[0]
        if params
        else None
        for name in ("epistemic", "aleatoric")
    ]
    return {
        "rows_at_last_fit": fitted["rows"] if fitted else None,
        "metric_refits": metric["counters"]["num_refits"],
        "scales": scales,
    }


def run_enn(seed):
    import enn

    with tempfile.TemporaryDirectory() as directory:
        store = Path(directory) / "enn"
        optimizer = trial.make_optimizer(seed, store, "ucb_fit")
        xs, ys, fits = [], [], []
        for _ in range(task.NUM_ROUNDS):
            x, y, _ = trial.run_rounds(optimizer, 1, task.evaluate)
            xs.append(x[0])
            ys.append(y[0])
            fits.append(last_fit(store))
        del optimizer
        meta = {
            "package": enn.__file__,
            "fits": fits,
            **provenance.store_evidence(store),
            **provenance.optimizer_evidence(store),
        }
    return np.stack(xs), np.stack(ys), meta


def run_random(seed):
    shape = (task.NUM_ROUNDS, task.NUM_ARMS, task.DIM)
    x = np.random.default_rng(seed).uniform(task.LOWER, task.UPPER, shape)
    y = task.evaluate(x.reshape(-1, task.DIM)).reshape(shape[:2])
    return x, y, {}


def main():
    parser = argparse.ArgumentParser(
        description="Run TuRBO-ENN or random arms on 200-dimensional Ackley."
    )
    parser.add_argument("method", choices=("enn", "random"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for seed in args.seeds:
        x, y, meta = {"enn": run_enn, "random": run_random}[args.method](seed)
        target = args.out / args.method / f"rep_{seed:03d}"
        target.mkdir(parents=True)
        np.savez_compressed(target / "rounds.npz", x=x, y=y)
        meta = {"seed": seed, "method": args.method, **meta}
        (target / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(args.method, seed, y.max(), flush=True)


if __name__ == "__main__":
    main()
