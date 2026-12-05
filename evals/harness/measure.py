from __future__ import annotations

import os
from pathlib import Path

IO_KEYS = ("read_bytes", "write_bytes", "cancelled_write_bytes", "syscr", "syscw")
WORK_PARENT_ENV = "ENN_EVAL_WORK_PARENT"
DEFAULT_WORK_PARENT = Path.home() / ".cache" / "enn_evals"


def io_counters() -> dict[str, float]:
    try:
        text = Path("/proc/self/io").read_text(encoding="ascii")
    except OSError:
        return dict.fromkeys(IO_KEYS, float("nan"))
    fields = dict(line.split(": ") for line in text.splitlines() if ": " in line)
    return {key: float(fields.get(key, "nan")) for key in IO_KEYS}


def io_delta(before: dict, after: dict, per: float, prefix: str) -> dict[str, float]:
    return {f"{prefix}_{k}": (after[k] - before[k]) / max(per, 1.0) for k in IO_KEYS}


def work_parent(explicit: str | None = None) -> str:
    path = Path(explicit or os.environ.get(WORK_PARENT_ENV) or DEFAULT_WORK_PARENT)
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def fs_type(path: str) -> str:
    best, kind = "", "unknown"
    real = os.path.realpath(path)
    try:
        lines = Path("/proc/mounts").read_text(encoding="ascii").splitlines()
    except OSError:
        return kind
    for line in lines:
        parts = line.split()
        mount = parts[1] if len(parts) > 2 else ""
        inside = real == mount or real.startswith(mount.rstrip("/") + "/")
        if inside and len(mount) > len(best):
            best, kind = mount, parts[2]
    return kind
