from __future__ import annotations

from dataclasses import dataclass

from enn._rust import validate_candidate_counts

from .candidate_rv import CandidateRV
from .raasp_driver import RAASPDriver

_COUNT_FIELDS = (
    "min_candidates",
    "max_candidates",
    "num_candidates_per_dim",
    "num_candidates_per_arm",
)


@dataclass(frozen=True)
class CandidateGenConfig:
    candidate_rv: CandidateRV | None = None
    min_candidates: int | None = None
    max_candidates: int | None = None
    num_candidates_per_dim: int | None = None
    num_candidates_per_arm: int | None = None
    raasp_driver: RAASPDriver = RAASPDriver.ORIG

    def __post_init__(self) -> None:
        if self.candidate_rv is not None and not isinstance(
            self.candidate_rv, CandidateRV
        ):
            raise ValueError(
                f"candidate_rv must be a CandidateRV enum, got {self.candidate_rv!r}"
            )
        validate_candidate_counts(self.counts())

    def counts(self) -> dict[str, int]:
        values = {name: getattr(self, name) for name in _COUNT_FIELDS}
        return {name: int(v) for name, v in values.items() if v is not None}
