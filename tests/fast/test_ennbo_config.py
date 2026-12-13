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
    assert "index_compact_rows_per_fragment" in text
    assert "pending_flush_threshold" in text
    assert "pending_hard_flush_threshold" in text
    assert "structured_build_row_limit" in text
    assert "search_beam_width" in text
    assert "exhaustive_search_row_limit" in text
    assert "skip_refinement_row_limit" in text
    assert "search_fragment_budget_max" in text
    assert "index_compact_rows_per_fragment = 10000" in text
    assert "pending_flush_threshold = 250" in text
    assert "pending_hard_flush_threshold = 3000" in text
    assert "structured_build_row_limit = 1024" in text
    assert "search_beam_width = 1" in text
    assert "exhaustive_search_row_limit = 2500" in text
    assert "skip_refinement_row_limit = 150000" in text
    assert "search_fragment_budget_max = 1" in text


def test_ensure_config_file_creates_defaults(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    assert not cfg.exists()
    set_config_path(str(cfg))
    try:
        _assert_default_config_written(cfg)
    finally:
        set_config_path(None)


def test_missing_hard_key_with_elevated_soft_preserves_soft(tmp_path: Path) -> None:
    """Absent hard must not wipe soft>1000 via full-default-fallback (Q5)."""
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
    assert "pending_hard_flush_threshold" not in text


def test_invalid_config_aborts_with_named_key(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("[bpann]\npending_flush_treshold = 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pending_flush_treshold"):
        set_config_path(str(cfg))
    set_config_path(None)


def test_invalid_config_aborts_model_construction(tmp_path: Path) -> None:
    cfg = tmp_path / "config.toml"
    cfg.write_text("[bpann]\npending_flush_threshold = 10\n", encoding="utf-8")
    set_config_path(str(cfg))
    try:
        cfg.write_text("[bpan]\npending_flush_threshold = 10\n", encoding="utf-8")
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="bpan"):
            EpistemicNearestNeighbors(
                rng.random((5, 2)),
                rng.standard_normal((5, 1)),
                work_dir=str(tmp_path / "model"),
            )
    finally:
        set_config_path(None)
