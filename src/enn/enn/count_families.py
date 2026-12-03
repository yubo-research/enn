from __future__ import annotations

import numbers
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Binomial:

    num_trials: int

    def __post_init__(self) -> None:
        n = self.num_trials
        if isinstance(n, bool) or not isinstance(n, numbers.Integral):
            raise TypeError(f"Binomial num_trials must be an integer, got {n!r}")
        object.__setattr__(self, "num_trials", int(n))

    def spec(self) -> tuple:
        return ("binomial", self.num_trials, None, None)


@dataclass(frozen=True)
class Bernoulli(Binomial):

    num_trials: int = field(default=1, init=False)


@dataclass(frozen=True)
class Poisson:

    def spec(self) -> tuple:
        return ("poisson", None, None, None)
