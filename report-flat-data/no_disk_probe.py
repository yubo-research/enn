import os

import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_params import ENNParams


def use_a_flat_model(x, y):
    model = EpistemicNearestNeighbors(
        x[:0], y[:0], weighting=True, backing_store="flat"
    )
    for i in range(len(x)):
        model.add(x[i : i + 1], y[i : i + 1])
    model.replace_rows([5], [[2.0]])
    model.posterior(x[:100], params=ENNParams(10, 1.0, 0.1))


def main():
    x = np.random.default_rng(0).random((1500, 300))
    y = np.sin(6 * x[:, :1])
    os.path.exists("/probe-start")
    use_a_flat_model(x, y)
    os.path.exists("/probe-end")


main()
