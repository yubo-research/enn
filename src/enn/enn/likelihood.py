
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .count_families import Bernoulli, Binomial, Poisson
from .uncertainty import Uncertainty, kind_name

_INF = float("inf")


@dataclass(frozen=True)
class Gaussian:

    def spec(self) -> tuple:
        return ("gaussian", None, None, None)


@dataclass(frozen=True)
class Censored:

    lo: float = -_INF
    hi: float = _INF

    def spec(self) -> tuple:
        lo = None if self.lo in (-_INF, _INF) else float(self.lo)
        hi = None if self.hi in (-_INF, _INF) else float(self.hi)
        return ("censored", None, lo, hi)


Likelihood = Gaussian | Censored | Binomial | Poisson
FamilyLike = Likelihood | str | tuple


_BY_NAME = {"gaussian": Gaussian, "bernoulli": Bernoulli, "poisson": Poisson}


def as_family(family: FamilyLike) -> Likelihood:
    if isinstance(family, (Gaussian, Censored, Binomial, Poisson)):
        return family
    if isinstance(family, str) and family.lower() in _BY_NAME:
        return _BY_NAME[family.lower()]()
    if isinstance(family, tuple) and len(family) == 2 and family[0] == "binomial":
        return Binomial(int(family[1]))
    raise ValueError(f"unsupported likelihood family {family!r}")


def from_spec(spec: Sequence) -> Likelihood:
    name, num_trials, lo, hi = spec
    if name == "censored":
        return Censored(-_INF if lo is None else float(lo), _INF if hi is None else float(hi))
    if name == "binomial":
        return Bernoulli() if int(num_trials) == 1 else Binomial(int(num_trials))
    return _BY_NAME[name]()


def resolve_specs(
    families: FamilyLike | Sequence[FamilyLike] | None, num_metrics: int
) -> list[tuple] | None:
    if families is None:
        return None
    single = isinstance(families, (str, Gaussian, Censored, Binomial, Poisson)) or (
        isinstance(families, tuple) and len(families) == 2 and families[0] == "binomial"
    )
    items = [families for _ in range(num_metrics)] if single else list(families)
    return [as_family(f).spec() for f in items]


__all__ = [
    "Bernoulli",
    "Binomial",
    "Censored",
    "Gaussian",
    "Poisson",
    "Uncertainty",
    "as_family",
    "from_spec",
    "kind_name",
    "resolve_specs",
]
