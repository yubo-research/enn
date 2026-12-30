from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from .enn_fit_config import ENNFitConfig
from .enn_x_scaling import validate_tied_dims


def validate_enn_placement(work_dir):
    from enn._rust import validate_enn_placement as rust_validate

    rust_validate(os.fspath(work_dir))


@dataclass(frozen=True)
class ENNSurrogateConfig:
    k: int | None = None
    fit: ENNFitConfig = field(default_factory=ENNFitConfig)
    weighting: bool = False
    tied_dims: tuple = ()
    families: Any = None
    backing_store: str = "lsm"

    def __post_init__(self) -> None:
        self._check_tied_dims()

    def _check_tied_dims(self) -> None:
        if not self.tied_dims:
            return
        object.__setattr__(self, "tied_dims", validate_tied_dims(self.tied_dims))

    @property
    def num_fit_samples(self) -> int | None:
        return self.fit.num_fit_samples

    @property
    def num_fit_candidates(self) -> int | None:
        return self.fit.num_fit_candidates
