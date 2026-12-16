import json
import sys
import tempfile

import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params_class import ENNParams


def clustered_rows(rng, d, eps):
    n = {10: 300_000, 100: 30_000, 1000: 3_000}[d]
    centres = rng.uniform(size=(n // 100, d))
    x = np.repeat(centres, 100, axis=0) + eps * rng.normal(size=(n, d))
    w = rng.normal(size=d) / np.sqrt(d)
    return x, np.sin(3 * x @ w)[:, None]


def posterior_rows(m, rng, x, y, d, eps):
    rows = []
    qi = rng.choice(len(x), 200, replace=False)
    q_near = x[qi] + 0.1 * eps * rng.normal(size=(200, d))
    for ale in [0.0, 1e-6, 1e-3]:
        p = ENNParams(
            k_num_neighbors=10,
            epistemic_variance_scale=1.0,
            aleatoric_variance_scale=ale,
        )
        for name, q in [("stored", x[qi]), ("near", q_near)]:
            post = m.posterior(q, params=p)
            mean = post.mean() if callable(post.mean) else post.mean
            rows.append(
                {
                    "d": d,
                    "eps": eps,
                    "ale": ale,
                    "q": name,
                    "mean": np.asarray(mean).ravel().tolist(),
                    "se": np.asarray(post.latent_se()).ravel().tolist(),
                    "y": y[qi, 0].tolist(),
                }
            )
    return rows


def main(out_path, tmp_dir):
    out = []
    for d, eps in [(10, 1e-3), (100, 1e-3), (100, 1e-2), (1000, 1e-3)]:
        rng = np.random.default_rng(0)
        x, y = clustered_rows(rng, d, eps)
        with tempfile.TemporaryDirectory(dir=tmp_dir) as wd:
            m = EpistemicNearestNeighbors(x, y, work_dir=wd)
            m.ensure_index_sync()
            out += posterior_rows(m, rng, x, y, d, eps)
    with open(out_path, "w") as f:
        json.dump(out, f)


main(sys.argv[1], sys.argv[2])
