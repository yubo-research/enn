
from __future__ import annotations

import numpy as np

from .likelihood import Likelihood, Uncertainty, from_spec, kind_name


class ENNDistribution:

    def __init__(self, inner) -> None:
        self._inner = inner

    @staticmethod
    def _wrap(inner) -> ENNDistribution:
        cls = ENNNormal if bool(inner.is_closed_form) else ENNDistribution
        return cls(inner)

    @property
    def families(self) -> tuple[Likelihood, ...]:
        return tuple(from_spec(s) for s in self._inner.families)

    @property
    def idx(self) -> np.ndarray | None:
        idx = self._inner.idx
        return None if idx is None else np.asarray(idx)

    def mean(self) -> np.ndarray:
        return np.asarray(self._inner.natural_mean(), dtype=float)

    def latent_mean(self) -> np.ndarray:
        return np.asarray(self._inner.latent_mean(), dtype=float)

    def latent_se(self, kind: Uncertainty | str | None = None) -> np.ndarray:
        return np.asarray(self._inner.latent_se(kind_name(kind)), dtype=float)

    def confidence_bounds(
        self, level: float = 0.95, kind: Uncertainty | str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self._inner.confidence_bounds(float(level), kind_name(kind))
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)

    def latent_confidence_bounds(
        self, level: float = 0.95, kind: Uncertainty | str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self._inner.latent_confidence_bounds(float(level), kind_name(kind))
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)

    def sample(
        self,
        num_samples: int,
        seed: int,
        kind: Uncertainty | str | None = None,
        clip: float | None = None,
    ) -> np.ndarray:
        draws = self._inner.sample(int(num_samples), int(seed), kind_name(kind), clip)
        return np.asarray(draws, dtype=float)

    def log_prob(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(self._inner.log_prob(np.asarray(y, dtype=float)), dtype=float)

    def _calibrated(self, a, b, c) -> ENNDistribution:
        return ENNDistribution._wrap(self._inner.calibrated(a, b, c))


class ENNNormal(ENNDistribution):

    @property
    def mu(self) -> np.ndarray:
        return self.latent_mean()

    @property
    def se(self) -> np.ndarray:
        return self.latent_se("total")

    @property
    def se_epi(self) -> np.ndarray:
        return self.latent_se("epistemic")

    @property
    def se_ale(self) -> np.ndarray:
        return self.latent_se("aleatoric")
