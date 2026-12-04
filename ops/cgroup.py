from __future__ import annotations

import math
from pathlib import Path

EVAL_CPUS = 1
EVAL_MEMORY_BYTES = 200_000_000
SINGLE_THREAD_ENV = {
    "RAYON_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
CGROUP_ROOT = Path("/sys/fs/cgroup")
MIB = 1024.0 * 1024.0


def scope_command(command: list[str], env: dict[str, str] | None = None) -> list[str]:
    """Wrap ``command`` in a transient systemd scope with the eval CPU and memory caps.

    ``MemoryMax`` bounds RAM plus page cache; swap is disabled so the cap is real.
    """
    env_prefix = ["env", *(f"{k}={v}" for k, v in env.items())] if env else []
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        f"--property=CPUQuota={EVAL_CPUS * 100}%",
        f"--property=MemoryMax={EVAL_MEMORY_BYTES}",
        "--property=MemorySwapMax=0",
        "--",
        *env_prefix,
        *command,
    ]


def own_cgroup_dir(proc_cgroup: str | None = None) -> Path | None:
    """Return this process's cgroup v2 directory, or ``None`` when unavailable."""
    if proc_cgroup is None:
        try:
            proc_cgroup = Path("/proc/self/cgroup").read_text(encoding="ascii")
        except OSError:
            return None
    for line in proc_cgroup.splitlines():
        if line.startswith("0::"):
            return CGROUP_ROOT / line[3:].lstrip("/")
    return None


def read_cgroup_file(name: str, cgroup_dir: Path | None = None) -> str:
    base = own_cgroup_dir() if cgroup_dir is None else cgroup_dir
    if base is None:
        return "unknown"
    try:
        return (base / name).read_text(encoding="ascii").strip()
    except OSError:
        return "unknown"


def cgroup_mib(name: str, cgroup_dir: Path | None = None) -> float:
    text = read_cgroup_file(name, cgroup_dir)
    try:
        return int(text) / MIB
    except ValueError:
        return math.nan


def cgroup_stat_mib(field: str, cgroup_dir: Path | None = None) -> float:
    for line in read_cgroup_file("memory.stat", cgroup_dir).splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == field:
            try:
                return int(parts[1]) / MIB
            except ValueError:
                return math.nan
    return math.nan


PRESSURE_RESOURCES = ("io", "cpu", "memory")


def cgroup_stall_seconds(cgroup_dir: Path | None = None) -> dict[str, float]:
    """Seconds this cgroup has had some task stalled on each resource (PSI ``some total``).

    The I/O figure counts time waiting for the block layer (reads and dirty-page
    throttling), the CPU figure time runnable but not running, the memory figure
    time in reclaim. Each is NaN where pressure accounting is unavailable.
    """
    out = {}
    for res in PRESSURE_RESOURCES:
        text = read_cgroup_file(f"{res}.pressure", cgroup_dir)
        total = math.nan
        for line in text.splitlines():
            fields = dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)
            if line.startswith("some") and "total" in fields:
                total = int(fields["total"]) / 1e6
        out[res] = total
    return out


def cgroup_limits(cgroup_dir: Path | None = None) -> dict[str, str]:
    """Report the limits actually in force, so output shows the envelope it ran in."""
    return {
        "cpu.max": read_cgroup_file("cpu.max", cgroup_dir),
        "memory.max": read_cgroup_file("memory.max", cgroup_dir),
        "memory.swap.max": read_cgroup_file("memory.swap.max", cgroup_dir),
    }


def reclaim_page_cache(cgroup_dir: Path | None = None) -> bool:
    """Ask the kernel to reclaim this cgroup's page cache, memory-mapped pages included.

    ``POSIX_FADV_DONTNEED`` skips pages that a process has mapped, so it cannot make
    an mmap-backed store cold. ``memory.reclaim`` can. With swap disabled only file
    pages are reclaimable, so the kernel reports a short reclaim (``EAGAIN``); that is
    the expected outcome, not a failure. Returns ``False`` when the interface is absent.
    """
    base = own_cgroup_dir() if cgroup_dir is None else cgroup_dir
    if base is None:
        return False
    target = read_cgroup_file("memory.current", base)
    if not target.isdigit():
        return False
    try:
        (base / "memory.reclaim").write_text(target, encoding="ascii")
    except BlockingIOError:
        return True
    except OSError:
        return False
    return True
