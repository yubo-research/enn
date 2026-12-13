from __future__ import annotations

import atexit
import contextlib
import fcntl
import os
import re
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

DEFAULT_PREFIX = "enn_work_dirs_"
OWNER_LOCK = ".enn_work_dir_owner.lock"
_OWNER_MARK = re.compile(r"_pid(\d+)-[A-Za-z0-9_]+$")
_held_locks: dict[str, int] = {}


def owner_pid(name: str) -> int | None:
    match = _OWNER_MARK.search(name)
    return int(match.group(1)) if match else None


def _made_here_and_owner_lock_released(entry: Path) -> bool:
    try:
        fd = os.open(entry / OWNER_LOCK, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    finally:
        os.close(fd)
    return True


def sweep_stale_work_dirs(parent: str | Path | None = None) -> list[Path]:
    root = Path(parent) if parent is not None else Path(tempfile.gettempdir())
    removed: list[Path] = []
    with contextlib.suppress(OSError):
        for entry in root.iterdir():
            if owner_pid(entry.name) is None or entry.is_symlink():
                continue
            if entry.is_dir() and _made_here_and_owner_lock_released(entry):
                shutil.rmtree(entry, ignore_errors=True)
                removed.append(entry)
    return removed


def _claim(path: str) -> None:
    staged = os.path.join(path, OWNER_LOCK + ".tmp")
    fd = os.open(staged, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.rename(staged, os.path.join(path, OWNER_LOCK))
    _held_locks[path] = fd


def _release(path: str) -> None:
    fd = _held_locks.pop(path, None)
    if fd is not None:
        os.close(fd)


def _make_owned_dir(prefix: str, parent: str | Path | None) -> str:
    sweep_stale_work_dirs(parent)
    path = tempfile.mkdtemp(
        prefix=f"{prefix}pid{os.getpid()}-",
        dir=None if parent is None else str(parent),
    )
    _claim(path)
    return path


def _remove_owned_dir(path: str, owner: int) -> None:
    if os.getpid() == owner:
        shutil.rmtree(path, ignore_errors=True)
        _release(path)


def fresh_work_dir(
    prefix: str = DEFAULT_PREFIX, parent: str | Path | None = None
) -> str:
    path = _make_owned_dir(prefix, parent)
    atexit.register(_remove_owned_dir, path, os.getpid())
    return path


@contextlib.contextmanager
def scoped_work_dir(
    prefix: str = DEFAULT_PREFIX, parent: str | Path | None = None
) -> Iterator[str]:
    path = _make_owned_dir(prefix, parent)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
        _release(path)
