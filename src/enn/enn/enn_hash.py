from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from enn._rust import normal_hash_philox as _rust_hash_philox
from enn._rust import normal_hash_splitmix as _rust_hash_splitmix


def normal_hash_philox(
    function_seeds: np.ndarray, data_indices: np.ndarray, num_metrics: int
) -> np.ndarray:
    import numpy as np

    function_seeds = np.asarray(function_seeds, dtype=np.int64)
    data_indices = np.asarray(data_indices)
    return np.asarray(
        _rust_hash_philox(function_seeds, data_indices, num_metrics), dtype=float
    )


def normal_hash_splitmix(
    function_seeds: np.ndarray, data_indices: np.ndarray, num_metrics: int
) -> np.ndarray:
    import numpy as np

    function_seeds = np.asarray(function_seeds, dtype=np.int64)
    data_indices = np.asarray(data_indices)
    return np.asarray(
        _rust_hash_splitmix(function_seeds, data_indices, num_metrics), dtype=float
    )
