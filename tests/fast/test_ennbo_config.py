from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from enn._rust import ensure_config_file, set_config_path
from enn.enn.enn_class import EpistemicNearestNeighbors


def _assert_default_config_written(cfg: Path) -> None:
    path = ensure_config_file()
    assert Path(path) == cfg
    assert cfg.is_file()
    text = cfg.read_text(encoding="utf-8")
    assert "[bpann]" in text
    for retired in (
        "pending_flush_threshold",
        "pending_hard_flush_threshold",
        "search_beam_width",
        "index_compact_rows_per_fragment",
        "exhaustive_search_row_limit",
    ):
        assert retired not in text


def test_ensure_config_file_creates_defaults(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    assert not cfg.exists()
    set_config_path(str(cfg))
    try:
        _assert_default_config_written(cfg)
    finally:
        set_config_path(None)


def test_retired_flush_threshold_keys_still_load(tmp_path: Path) -> None:
    """Config files written before deferral was removed must keep loading unchanged."""
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "[bpann]\npending_flush_threshold = 2000\nsearch_beam_width = 1\n",
        encoding="utf-8",
    )
    set_config_path(str(cfg))
    try:
        path = ensure_config_file()
    finally:
        set_config_path(None)
    assert Path(path) == cfg
    text = cfg.read_text(encoding="utf-8")
    assert "pending_flush_threshold = 2000" in text


def test_invalid_config_aborts_with_named_key(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("[bpann]\nio_pace_byte_per_s = 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="io_pace_byte_per_s"):
        set_config_path(str(cfg))
    set_config_path(None)


def test_invalid_config_aborts_model_construction(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("[bpann]\nio_pace_bytes_per_s = 10\n", encoding="utf-8")
    set_config_path(str(cfg))
    try:
        cfg.write_text("[bpan]\nio_pace_bytes_per_s = 10\n", encoding="utf-8")
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="bpan"):
            EpistemicNearestNeighbors(
                rng.random((5, 2)),
                rng.standard_normal((5, 1)),
                work_dir=str(tmp_path / "model"),
            )
    finally:
        set_config_path(None)
