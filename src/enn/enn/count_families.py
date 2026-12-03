from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Binomial:

    num_trials: int

    def spec(self) -> tuple:
        return ("binomial", int(self.num_trials), None, None)


@dataclass(frozen=True)
class Bernoulli(Binomial):

    num_trials: int = 1


@dataclass(frozen=True)
class Poisson:

    def spec(self) -> tuple:
        return ("poisson", None, None, None)
