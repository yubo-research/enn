import json
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np

from enn import _rust

tag = sys.argv[2]
SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
D, R, N, NT, K = 52, 6, 1000, 2000, 10


def scen(name, rng, n):
    x = rng.standard_normal((n, D))
    beta = np.zeros(D)
    beta[:R] = 1.0
    if name == "correlated":
        for j in range(R, D):
            x[:, j] = 0.8 * x[:, j % R] + 0.6 * x[:, j]
    if name == "zeros":
        x = np.where(rng.random((n, D)) < 0.7, 0.0, np.exp(x))
    f = 2 * x[:, 0] * x[:, 1] if name == "interaction" else x @ beta
    sd = float(np.std(f))
    if name == "low_snr":
        e = 3 * sd * rng.standard_normal(n)
    elif name == "student_t":
        e = 0.5 * sd * rng.standard_t(2, n)
    else:
        e = 0.5 * sd * rng.standard_normal(n)
    return x, (f + e)


def knn_nmse(w, xtr, ytr, xte, yte):
    s = np.sqrt(np.asarray(w))
    a = xtr * s
    b = xte * s
    d = (b * b).sum(1)[:, None] - 2 * b @ a.T + (a * a).sum(1)[None]
    idx = np.argpartition(d, K, axis=1)[:, :K]
    return float(np.mean((ytr[idx].mean(1) - yte) ** 2) / np.var(yte))


out = {}
for name in [
    "independent",
    "correlated",
    "interaction",
    "low_snr",
    "student_t",
    "zeros",
]:
    rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        xtr, ytr = scen(name, rng, N)
        xte, yte = scen(name, rng, NT)
        w, gain = _rust.auto_weights(xtr, ytr.reshape(-1, 1), K, [])
        w = np.asarray(w)
        kept = np.isfinite(gain) and gain > 0
        wa = w if kept else np.ones(D)
        true = np.full(D, 1e-6)
        true[: R if name != "interaction" else 2] = 1
        rows.append(
            (
                kept,
                knn_nmse(np.ones(D), xtr, ytr, xte, yte),
                knn_nmse(wa, xtr, ytr, xte, yte),
                knn_nmse(true, xtr, ytr, xte, yte),
            )
        )
    r = np.array(rows, dtype=float)
    out[name] = {
        "kept": int(r[:, 0].sum()),
        "unit": r[:, 1].mean(),
        "auto": r[:, 2].mean(),
        "true": r[:, 3].mean(),
    }
    print(tag, name, json.dumps(out[name]), flush=True)
with open(f"issue53_{tag}.json", "w") as fh:
    json.dump(out, fh, indent=1)
