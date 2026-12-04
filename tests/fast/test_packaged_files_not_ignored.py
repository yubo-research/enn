import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Trees that maturin copies into the sdist/wheel. maturin drops files matched by
# .gitignore even when git tracks them, so a tracked-but-ignored file here is
# silently missing from the published package (0.4.0 shipped without enn/__init__.py).
PACKAGED_PATHS = ("src", "rust/crates", "pyproject.toml", "README.md", "LICENSE")


def test_tracked_packaged_files_are_not_gitignored():
    if shutil.which("git") is None or not (REPO / ".git").exists():
        pytest.skip("needs a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--ignored", "--exclude-standard", "--"]
        + list(PACKAGED_PATHS),
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out == [], out
