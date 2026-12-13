"""Describe the machine an experiment runs on, and check its CPU limit by measurement.

``machine_spec`` collects what a reader needs to compare runs across machines: CPU
identity and flags, visible and allowed CPUs, cgroup CPU and memory limits, memory,
kernel, disks, library versions and (on Modal) the region, cloud and task id.

``check_cpu_limit`` checks the CPU limit two ways. It reads the cgroup quota, and it
measures how many CPUs the container really runs at once. ``process_time`` and
cgroup ``cpuacct`` cannot measure the second: under Modal's gVisor sandbox they
count throttled time as CPU time (measured 2026-12-07: a process limited to a
quarter CPU reported 0.9 CPU-seconds per second). Instead ``on_cpu_fraction``
busy-loops and counts the gaps in its own clock reads as time it was not running,
so the sum over concurrent workers is the number of CPUs actually used at once.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from ops.cgroup import CGROUP_ROOT, EVAL_CPUS, own_cgroup_dir

DESCHEDULED_NS = 100_000
CHECK_WORKERS = (1, 2)
CHECK_SECONDS = 1.0
# Measured concurrency with cpu=(1,1) on Modal was 0.99-1.07 for 2 and 4 busy
# workers (1.00 under the local 1-CPU scope; 2.00 with no limit). Descheduling
# gaps shorter than DESCHEDULED_NS count as running, which reads slightly high.
# The tolerance separates one CPU from two; the cgroup quota is checked exactly.
CPU_TOLERANCE = 0.25
CGROUP_V1_CPU_FILES = {
    "v1_quota_us": "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
    "v1_period_us": "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
    "v1_shares": "/sys/fs/cgroup/cpu/cpu.shares",
    "v1_cpuset": "/sys/fs/cgroup/cpuset/cpuset.cpus",
}
CGROUP_V1_MEMORY_FILES = {
    "v1_limit_bytes": "/sys/fs/cgroup/memory/memory.limit_in_bytes",
}
CPUINFO_KEYS = (
    "vendor_id",
    "cpu family",
    "model",
    "model name",
    "stepping",
    "microcode",
    "cpu MHz",
    "cache size",
    "siblings",
    "cpu cores",
    "bogomips",
)
MEMINFO_KEYS = ("MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal")
ENV_PREFIXES = ("MODAL_",)
SECRET_WORDS = ("TOKEN", "SECRET", "KEY", "PASSWORD")
PACKAGES = ("numpy", "scipy", "click", "nds", "modal")
DISK_PATHS = ("/", "/tmp")

Spec = dict[str, object]


def on_cpu_fraction(seconds: float) -> tuple[float, int]:
    """Busy-loop for ``seconds``; return (fraction of the time on a CPU, iterations)."""
    clock = time.perf_counter_ns
    start = last = clock()
    end = start + int(seconds * 1e9)
    iterations = descheduled = 0
    while last < end:
        for _ in range(200):
            iterations += 1
        now = clock()
        if now - last > DESCHEDULED_NS:
            descheduled += now - last
        last = now
    return 1.0 - descheduled / (last - start), iterations


WORKER_CODE = (
    "import sys; from ops.machine_spec import on_cpu_fraction; "
    "print(*on_cpu_fraction(float(sys.argv[1])))"
)


def measure_concurrency(workers: int, seconds: float, cwd: Path) -> dict[str, float]:
    """Run ``workers`` busy processes at once; sum their on-CPU fractions."""
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", WORKER_CODE, str(seconds)],
            stdout=subprocess.PIPE,
            text=True,
            cwd=str(cwd),
        )
        for _ in range(workers)
    ]
    outputs = [proc.communicate()[0].split() for proc in procs]
    fractions = [float(out[0]) for out in outputs]
    iterations = sum(int(out[1]) for out in outputs)
    return {
        "workers": workers,
        "cpus_in_use": sum(fractions),
        "iterations_per_s": iterations / seconds,
    }


def quota_cpus(cpu: dict[str, str | None]) -> float | None:
    """CPUs allowed by the cgroup quota, or None when there is no quota or no file."""
    v2 = (cpu.get("v2_max") or "").split()
    quota, period = (
        v2 if len(v2) == 2 else (cpu.get("v1_quota_us"), cpu.get("v1_period_us"))
    )
    try:
        quota_us, period_us = int(quota), int(period)
    except (TypeError, ValueError):
        return None
    return quota_us / period_us if quota_us > 0 and period_us > 0 else None


def cpu_limit_violations(
    allowed: float | None, measured: Iterable[dict[str, float]], expected: float
) -> list[str]:
    """Why the container does not hold ``expected`` CPUs (empty when it does)."""
    problems = []
    if allowed is not None and allowed > expected:
        problems.append(f"cgroup quota allows {allowed:g} CPUs, expected {expected:g}")
    for m in measured:
        if m["cpus_in_use"] > expected * (1 + CPU_TOLERANCE):
            problems.append(
                f"{m['workers']} busy workers ran on {m['cpus_in_use']:.2f} CPUs "
                f"at once, expected at most {expected:g}"
            )
    return problems


def cgroup_v2_file(name: str) -> str:
    """``name`` in this process's own cgroup v2 directory.

    A process started in a systemd scope (``ops.cgroup.scope_command``) has its
    limits in ``/sys/fs/cgroup/<its path>/``; the root directory holds no
    ``cpu.max`` or ``memory.max``. Inside a container's cgroup namespace the own
    directory is the root, so both cases resolve correctly.
    """
    return str((own_cgroup_dir() or CGROUP_ROOT) / name)


def cgroup_cpu_files() -> dict[str, str]:
    return {**CGROUP_V1_CPU_FILES, "v2_max": cgroup_v2_file("cpu.max")}


def cgroup_memory_files() -> dict[str, str]:
    return {**CGROUP_V1_MEMORY_FILES, "v2_max": cgroup_v2_file("memory.max")}


def check_cpu_limit(cwd: Path, expected: float = EVAL_CPUS) -> Spec:
    """Measure the CPU limit; ``violations`` lists every way it fails to hold."""
    cgroup = read_files(cgroup_cpu_files())
    measured = [measure_concurrency(k, CHECK_SECONDS, cwd) for k in CHECK_WORKERS]
    allowed = quota_cpus(cgroup)
    return {
        "expected_cpus": expected,
        "quota_cpus": allowed,
        "measured": measured,
        "violations": cpu_limit_violations(allowed, measured, expected),
    }


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def read_files(paths: dict[str, str]) -> dict[str, str | None]:
    return {key: read_text(path) for key, path in paths.items()}


def parse_cpuinfo(text: str) -> Spec:
    """The first processor's identity, its flags, and the number of processors."""
    blocks = [b for b in text.strip().split("\n\n") if b.strip()]
    first: dict[str, str] = {}
    for line in blocks[0].splitlines() if blocks else []:
        key, _, value = line.partition(":")
        first[key.strip()] = value.strip()
    info: Spec = {key: first[key] for key in CPUINFO_KEYS if key in first}
    info["flags"] = first.get("flags", "").split()
    info["processors"] = len(blocks)
    return info


def parse_meminfo(text: str) -> dict[str, int]:
    """Selected ``/proc/meminfo`` fields, in bytes."""
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        fields = rest.split()
        if key in MEMINFO_KEYS and fields:
            values[key] = int(fields[0]) * 1024
    return values


def platform_env(environ: dict[str, str]) -> dict[str, str]:
    """Platform variables (Modal region, cloud, task...), never credentials."""
    return {
        key: value
        for key, value in sorted(environ.items())
        if key.startswith(ENV_PREFIXES)
        and not any(word in key for word in SECRET_WORDS)
    }


def package_versions(names: Iterable[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def disks(paths: Iterable[str]) -> dict[str, dict[str, int]]:
    usage = {}
    for path in paths:
        if os.path.exists(path):
            total, used, free = shutil.disk_usage(path)
            usage[path] = {"total": total, "used": used, "free": free}
    return usage


def machine_spec(disk_paths: Iterable[str] = DISK_PATHS) -> Spec:
    """Everything about this machine that could make two runs' timings differ."""
    uname = platform.uname()
    return {
        "collected_at": time.time(),
        "hostname": uname.node,
        "kernel": f"{uname.system} {uname.release} {uname.version}",
        "machine": uname.machine,
        "cpu_count": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "cpuinfo": parse_cpuinfo(read_text("/proc/cpuinfo") or ""),
        "cgroup_cpu": read_files(cgroup_cpu_files()),
        "cgroup_memory": read_files(cgroup_memory_files()),
        "meminfo": parse_meminfo(read_text("/proc/meminfo") or ""),
        "disks": disks(disk_paths),
        "python": sys.version,
        "packages": package_versions(PACKAGES),
        "env": platform_env(dict(os.environ)),
    }


def summary_lines(spec: Spec) -> list[str]:
    """A short human-readable account of ``spec`` for the top of a log."""
    cpu, check = spec["cpuinfo"], spec.get("cpu_check") or {}
    env = spec["env"]
    lines = [
        f"machine: {spec['hostname']} {spec['kernel']} ({spec['machine']})",
        (
            f"cpu: {cpu.get('vendor_id')} family {cpu.get('cpu family')} model "
            f"{cpu.get('model')} ({cpu.get('model name')}), {cpu.get('cpu MHz')} MHz, "
            f"cache {cpu.get('cache size')}, {len(cpu['flags'])} flags"
        ),
        (
            f"cpus visible: {spec['cpu_count']}, affinity {spec['affinity']}, "
            f"cgroup quota {check.get('quota_cpus')} CPU"
        ),
        (
            f"memory: total {spec['meminfo'].get('MemTotal', 0) / 2**20:.0f} MiB, "
            f"cgroup {spec['cgroup_memory']}"
        ),
        (
            f"platform: {env.get('MODAL_CLOUD_PROVIDER')} {env.get('MODAL_REGION')} "
            f"task {env.get('MODAL_TASK_ID')}"
        ),
    ]
    lines += [
        f"cpu check: {m['workers']} busy worker(s) -> {m['cpus_in_use']:.2f} CPUs "
        f"in use, {m['iterations_per_s'] / 1e6:.1f} M iterations/s"
        for m in check.get("measured", [])
    ]
    lines += [f"CPU LIMIT VIOLATION: {v}" for v in check.get("violations", [])]
    return lines
