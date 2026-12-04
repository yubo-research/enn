
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .count_families import Bernoulli, Binomial, Poisson
from .uncertainty import Uncertainty, kind_name

_INF = float("inf")


@dataclass(frozen=True)
class Gaussian:
    pass


@dataclass(frozen=True)
class Censored:

    lo: float = -_INF
    hi: float = _INF


Likelihood = Gaussian | Censored | Binomial | Poisson
FamilyLike = Likelihood | str | tuple


_FAMILIES = (Gaussian, Censored, Binomial, Poisson)
_BY_NAME = {"gaussian": Gaussian, "bernoulli": Bernoulli, "poisson": Poisson}


def _is_binomial_pair(family: object) -> bool:
    return isinstance(family, tuple) and len(family) == 2 and family[0] == "binomial"


def as_family(family: FamilyLike) -> Likelihood:
    if isinstance(family, _FAMILIES):
        return family
    if isinstance(family, str) and family.lower() in _BY_NAME:
        return _BY_NAME[family.lower()]()
    if _is_binomial_pair(family):
        return Binomial(family[1])
    raise ValueError(f"unsupported likelihood family {family!r}")


def to_spec(family: Likelihood) -> tuple:
    if isinstance(family, Censored):
        return ("censored", None, float(family.lo), float(family.hi))
    if isinstance(family, Binomial):
        return ("binomial", family.num_trials, None, None)
    return (type(family).__name__.lower(), None, None, None)


def from_spec(spec: Sequence) -> Likelihood:
    name, num_trials, lo, hi = spec
    if name == "censored":
        return Censored(lo, hi)
    if name == "binomial":
        return Binomial(num_trials)
    return _BY_NAME[name]()


def resolve_specs(
    families: FamilyLike | Sequence[FamilyLike] | None, num_metrics: int
) -> list[tuple] | None:
    if families is None:
        return None
    single = isinstance(families, (str, *_FAMILIES)) or _is_binomial_pair(families)
    items = [families for _ in range(num_metrics)] if single else list(families)
    return [to_spec(as_family(f)) for f in items]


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
    "to_spec",
]
