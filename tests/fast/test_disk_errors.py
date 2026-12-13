from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
import pytest

from enn.enn.enn_class import EpistemicNearestNeighbors


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_unwritable_work_dir_raises_oserror_naming_the_path(tmp_path: Path) -> None:
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(stat.S_IRUSR | stat.S_IXUSR)
    work_dir = ro / "store"
    try:
        with pytest.raises(OSError, match=str(work_dir)):
            EpistemicNearestNeighbors(
                np.zeros((2, 2)), np.zeros((2, 1)), work_dir=str(work_dir)
            )
    finally:
        ro.chmod(stat.S_IRWXU)


def test_bad_argument_still_raises_valueerror(tmp_path: Path) -> None:
    model = EpistemicNearestNeighbors(
        np.zeros((2, 2)), np.zeros((2, 1)), work_dir=str(tmp_path / "m")
    )
    with pytest.raises(ValueError, match=r"expected \[2, 1\], got \[2, 2\]"):
        model.add(np.ones((2, 2)), np.ones((2, 2)))
