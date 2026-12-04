from __future__ import annotations

import numbers
from dataclasses import dataclass


@dataclass(frozen=True)
class Binomial:

    num_trials: int

    def __post_init__(self) -> None:
        n = self.num_trials
        if isinstance(n, bool) or not isinstance(n, numbers.Integral):
            raise TypeError(f"Binomial num_trials must be an integer, got {n!r}")
        object.__setattr__(self, "num_trials", int(n))


def Bernoulli() -> Binomial:
    return Binomial(1)


@dataclass(frozen=True)
class Poisson:
    pass
