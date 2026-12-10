from __future__ import annotations

import ctypes
import mmap
import os
import resource
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ops.cgroup import reclaim_page_cache

PAGE = mmap.PAGESIZE
MAP_FAILED = ctypes.c_void_p(-1).value
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.mmap.restype = ctypes.c_void_p
_LIBC.mmap.argtypes = (
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
)
_LIBC.munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
_LIBC.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p)


def store_files(root: str, exclude: str | None = None) -> Iterator[str]:
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if os.path.join(dirpath, d) != exclude]
        for name in names:
            yield os.path.join(dirpath, name)


def program_files(root: str, maps: str = "/proc/self/maps") -> list[str]:
    try:
        lines = Path(maps).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    inside = os.path.join(os.path.abspath(root), "")
    found = {ln.split(maxsplit=5)[5] for ln in lines if len(ln.split(maxsplit=5)) == 6}
    return sorted(
        p
        for p in found
        if p.startswith("/") and not p.startswith(inside) and os.path.isfile(p)
    )


def drop_file_cache(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fdatasync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _mincore_vector(fd: int, size: int) -> bytes | None:
    addr = _LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    if addr in (None, MAP_FAILED):
        return None
    vec = ctypes.create_string_buffer((size + PAGE - 1) // PAGE)
    rc = _LIBC.mincore(addr, size, vec)
    _LIBC.munmap(addr, size)
    return vec.raw if rc == 0 else None


def file_resident_pages(path: str) -> list[int]:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return []
    try:
        size = os.fstat(fd).st_size
        vec = _mincore_vector(fd, size) if size > 0 else None
    finally:
        os.close(fd)
    return [] if vec is None else [i for i, b in enumerate(vec) if b & 1]


def file_resident_bytes(path: str) -> int:
    return len(file_resident_pages(path)) * PAGE


def page_runs(pages: list[int]) -> Iterator[tuple[int, int]]:
    start = prev = None
    for p in pages:
        if prev is not None and p == prev + 1:
            prev = p
            continue
        if start is not None:
            yield start, prev - start + 1
        start = prev = p
    if start is not None:
        yield start, prev - start + 1


def reload_pages(path: str, pages: list[int]) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        for first, count in page_runs(pages):
            os.pread(fd, count * PAGE, first * PAGE)
    finally:
        os.close(fd)


def resident_bytes(root: str, exclude: str | None = None) -> int:
    return sum(file_resident_bytes(p) for p in store_files(root, exclude))


def _device_of(path: str) -> str | None:
    dev = os.stat(path).st_dev
    link = Path(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}")
    try:
        real = link.resolve()
    except OSError:
        return None
    disk = real.parent if (real / "partition").exists() else real
    return disk.name


@dataclass(frozen=True)
class DeviceReads:
    ios: float
    ms: float


def device_reads(disk: str | None) -> DeviceReads:
    if disk is None:
        return DeviceReads(float("nan"), float("nan"))
    try:
        fields = Path(f"/sys/block/{disk}/stat").read_text(encoding="ascii").split()
    except OSError:
        return DeviceReads(float("nan"), float("nan"))
    return DeviceReads(float(fields[0]), float(fields[3]))


def major_faults() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


class ColdStore:
    def __init__(
        self,
        root: str,
        warm_dir: str,
        warm_up: Callable[[], None],
        idle_s: float = 0.0,
    ) -> None:
        self.root = root
        self.warm_dir = warm_dir
        self.warm_up = warm_up
        self.idle_s = idle_s
        self.disk = _device_of(root)
        self.reclaimed = False

    def snapshot(self) -> dict[str, list[int]]:
        files = [*store_files(self.root, self.warm_dir), *program_files(self.root)]
        return {p: file_resident_pages(p) for p in files}

    def restore(self, snapshot: dict[str, list[int]]) -> None:
        for path, pages in snapshot.items():
            reload_pages(path, pages)

    def evict(self) -> int:
        for path in store_files(self.root):
            drop_file_cache(path)
        self.reclaimed = reclaim_page_cache()
        self.warm_up()
        resident = resident_bytes(self.root, exclude=self.warm_dir)
        time.sleep(self.idle_s)
        return resident


@dataclass
class CallProbe:
    store: ColdStore | None
    resident_before: int = 0
    faults0: int = 0
    dev0: DeviceReads = DeviceReads(0.0, 0.0)

    def start(self) -> None:
        self.resident_before = self.store.evict() if self.store else -1
        self.faults0 = major_faults()
        self.dev0 = device_reads(self.store.disk if self.store else None)

    def finish(self, prefix: str) -> dict[str, float]:
        dev1 = device_reads(self.store.disk if self.store else None)
        ios = dev1.ios - self.dev0.ios
        return {
            f"{prefix}_resident_kib": self.resident_before / 1024.0,
            f"{prefix}_major_faults": float(major_faults() - self.faults0),
            f"{prefix}_dev_read_ios": ios,
            f"{prefix}_dev_ms_per_read": (dev1.ms - self.dev0.ms) / ios
            if ios > 0
            else float("nan"),
        }
