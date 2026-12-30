from __future__ import annotations

import operator
import os
from typing import TYPE_CHECKING, Any

import numpy as np

from enn._rust import EpistemicNearestNeighbors as _RustENN
from enn.turbo.config.enn_surrogate_config import validate_enn_placement
from enn.turbo.config.enn_x_scaling import ENNMetricLearning

from .enn_class_support import _to_rust_seeds, rust_params
from .mbpann import MBPANNMetric

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .enn_distribution import ENNDistribution
    from .enn_params import ENNParams, PosteriorFlags
    from .likelihood import FamilyLike, Likelihood


class _EnnRustView:
    @property
    def tied_dims(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(int(i) for i in g) for g in self._rust_model.tied_groups())

    @property
    def metric_learning(self) -> ENNMetricLearning:
        if bool(self._rust_model.metric_learning_auto):
            return ENNMetricLearning.AUTO
        return ENNMetricLearning.NONE

    @property
    def backing_store(self) -> str:
        return str(self._rust_model.backing_store)

    @property
    def weighting(self) -> bool:
        return bool(self._rust_model.weighting)

    @property
    def metric(self) -> MBPANNMetric | None:
        if self.metric_learning != ENNMetricLearning.AUTO:
            return None
        return MBPANNMetric(self)


def _posterior_flags_coerced(flags):
    from .enn_params import PosteriorFlags

    return flags if flags is not None else PosteriorFlags()


def _rust_function_draw_kwargs(params, flags, seeds: list[int]) -> dict[str, Any]:
    return {
        "params": rust_params(params),
        "function_seeds": seeds,
        "exclude_nearest": flags.exclude_nearest,
    }


def _finalize_function_draw(
    x: np.ndarray, draws: np.ndarray, idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    idx_arr = np.asarray(idx, dtype=int)
    if idx_arr.size == 0:
        idx_arr = np.zeros((x.shape[0], 0), dtype=int)
    return np.asarray(draws, dtype=float), idx_arr


def _optional_float_array(a: np.ndarray | None) -> np.ndarray | None:
    return None if a is None else np.asarray(a, dtype=float)


def _optional_int_list(a: Sequence[int] | np.ndarray | None) -> list[int] | None:
    return None if a is None else [operator.index(v) for v in a]


class EpistemicNearestNeighbors(_EnnRustView):
    @staticmethod
    def _coerce_inputs(train_x, train_y, train_yvar):
        train_x = np.asarray(train_x, dtype=float)
        train_y = np.asarray(train_y, dtype=float)
        if train_yvar is not None:
            train_yvar = np.asarray(train_yvar, dtype=float)
        return train_x, train_y, train_yvar

    def __init__(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        train_yvar: np.ndarray | None = None,
        tied_dims: Sequence[Sequence[int]] | None = None,
        *,
        work_dir: str | os.PathLike[str] | None = None,
        weighting: bool = False,
        families: FamilyLike | Sequence[FamilyLike] | None = None,
        backing_store: str = "lsm",
    ) -> None:
        from .likelihood import resolve_specs

        groups = [list(map(int, g)) for g in tied_dims or ()]
        if work_dir is not None:
            validate_enn_placement(work_dir)
        train_x, train_y, train_yvar = self._coerce_inputs(train_x, train_y, train_yvar)
        specs = resolve_specs(families, train_y.shape[1] if train_y.ndim == 2 else 1)
        rust_kwargs: dict[str, Any] = {
            "train_x": train_x,
            "train_y": train_y,
            "work_dir": None if work_dir is None else os.fspath(work_dir),
            "train_yvar": train_yvar,
            "weighting": weighting,
            "tied_dims": groups,
            "backing_store": backing_store,
        }
        if specs is not None:
            rust_kwargs["families"] = specs
        self._rust_model = _RustENN(**rust_kwargs)

    @classmethod
    def open(cls, work_dir: str | os.PathLike[str]) -> EpistemicNearestNeighbors:
        validate_enn_placement(work_dir)
        self = cls.__new__(cls)
        self._rust_model = _RustENN.open(os.fspath(work_dir))
        return self

    def add(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        train_yvar: np.ndarray | None = None,
        *,
        num_trials: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        train_x, train_y, train_yvar = self._coerce_inputs(train_x, train_y, train_yvar)
        self._rust_model.add(
            train_x, train_y, train_yvar, _optional_int_list(num_trials)
        )

    def replace_rows(
        self,
        rows: Sequence[int] | np.ndarray,
        train_y: np.ndarray,
        train_yvar: np.ndarray | None = None,
        *,
        num_trials: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self._rust_model.replace_rows(
            _optional_int_list(rows),
            np.asarray(train_y, dtype=float),
            _optional_float_array(train_yvar),
            _optional_int_list(num_trials),
        )

    def row_trials(self, row: int) -> int:
        return int(self._rust_model.row_trials(row))

    def ensure_index_sync(self) -> None:
        self._rust_model.ensure_index_sync()

    def persist_index_to_disk(self) -> None:
        self._rust_model.persist_index_to_disk()

    def train_rows_at(
        self, indices: list[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        idx = [int(i) for i in np.asarray(indices, dtype=int).ravel()]
        x, y, yvar = self._rust_model.train_rows_at(idx)
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        yvar_arr = None if yvar is None else np.asarray(yvar, dtype=float)
        return x_arr, y_arr, yvar_arr

    def index_memory_bytes(self) -> int:
        return int(self._rust_model.index_memory_bytes())

    @property
    def families(self) -> tuple[Likelihood, ...]:
        from .likelihood import from_spec

        return tuple(from_spec(s) for s in self._rust_model.families)

    @property
    def num_outputs(self) -> int:
        return int(self._rust_model.num_outputs)

    @property
    def rust_backend(self):
        return self._rust_model

    @property
    def _x_scale(self) -> np.ndarray:
        return np.asarray(self._rust_model.x_scale_row, dtype=float)

    @property
    def _y_scale(self) -> np.ndarray:
        return np.asarray(self._rust_model.y_scale_row, dtype=float)

    @property
    def _train_y(self) -> np.ndarray:
        n = len(self)
        _, y, _ = self.train_rows_at(list(range(n)))
        return y

    def __len__(self) -> int:
        return len(self._rust_model)

    def posterior(
        self,
        x: np.ndarray,
        *,
        params: ENNParams,
        flags: PosteriorFlags | None = None,
    ) -> ENNDistribution:
        from .enn_distribution import ENNDistribution

        flags = _posterior_flags_coerced(flags)
        inner = self._rust_model.posterior(
            np.asarray(x, dtype=float),
            params=rust_params(params),
            exclude_nearest=flags.exclude_nearest,
        )
        return ENNDistribution._wrap(inner)

    def conditional_posterior(
        self,
        x_whatif: np.ndarray,
        y_whatif: np.ndarray,
        x: np.ndarray,
        *,
        params: ENNParams,
        flags: PosteriorFlags | None = None,
        yvar_whatif: np.ndarray | None = None,
    ) -> ENNDistribution:
        from .enn_distribution import ENNDistribution

        flags = _posterior_flags_coerced(flags)
        inner = self._rust_model.conditional_posterior(
            np.asarray(x_whatif, dtype=float),
            np.asarray(y_whatif, dtype=float),
            np.asarray(x, dtype=float),
            params=rust_params(params),
            exclude_nearest=flags.exclude_nearest,
            yvar_whatif=_optional_float_array(yvar_whatif),
        )
        return ENNDistribution._wrap(inner)

    def batch_posterior(
        self,
        x: np.ndarray,
        *,
        paramss: list[ENNParams],
        flags: PosteriorFlags | None = None,
    ) -> ENNDistribution:
        from .enn_distribution import ENNDistribution

        flags = _posterior_flags_coerced(flags)
        inner = self._rust_model.batch_posterior(
            np.asarray(x, dtype=float),
            paramss=[rust_params(p) for p in paramss],
            exclude_nearest=flags.exclude_nearest,
        )
        return ENNDistribution._wrap(inner)

    def neighbors(
        self, x: np.ndarray, k: int, *, exclude_nearest: bool = False
    ) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.asarray(
            self._rust_model.neighbors(x, int(k), exclude_nearest=exclude_nearest),
            dtype=np.int64,
        )

    def posterior_function_draw(
        self,
        x: np.ndarray,
        *,
        params: ENNParams,
        function_seeds: np.ndarray | list[int],
        flags: PosteriorFlags | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        flags = _posterior_flags_coerced(flags)
        x = np.asarray(x, dtype=float)
        seeds = _to_rust_seeds(function_seeds)
        kw = _rust_function_draw_kwargs(params, flags, seeds)
        draws, idx = self._rust_model.posterior_function_draw(x, **kw)
        return _finalize_function_draw(x, draws, idx)

    def conditional_posterior_function_draw(
        self,
        x_whatif: np.ndarray,
        y_whatif: np.ndarray,
        x: np.ndarray,
        *,
        params: ENNParams,
        function_seeds: np.ndarray | list[int],
        flags: PosteriorFlags | None = None,
        yvar_whatif: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        flags = _posterior_flags_coerced(flags)
        x = np.asarray(x, dtype=float)
        seeds = _to_rust_seeds(function_seeds)
        kw = _rust_function_draw_kwargs(params, flags, seeds)
        draws, idx = self._rust_model.conditional_posterior_function_draw(
            np.asarray(x_whatif, dtype=float),
            np.asarray(y_whatif, dtype=float),
            x,
            yvar_whatif=_optional_float_array(yvar_whatif),
            **kw,
        )
        return _finalize_function_draw(x, draws, idx)
