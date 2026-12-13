from __future__ import annotations

from enum import Enum


class Uncertainty(str, Enum):

    EPISTEMIC = "epistemic"
    ALEATORIC = "aleatoric"
    TOTAL = "total"


def kind_name(kind: Uncertainty | str | None) -> str | None:
    return None if kind is None else Uncertainty(kind).value
