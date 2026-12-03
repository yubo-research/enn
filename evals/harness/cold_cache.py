from __future__ import annotations

import ctypes
import mmap
import os
import resource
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


def _mincore_pages(fd: int, size: int) -> int:
    addr = _LIBC.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    if addr in (None, MAP_FAILED):
        return -1
    vec = ctypes.create_string_buffer((size + PAGE - 1) // PAGE)
    rc = _LIBC.mincore(addr, size, vec)
    _LIBC.munmap(addr, size)
    return sum(b & 1 for b in vec.raw) if rc == 0 else -1


def file_resident_bytes(path: str) -> int:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return 0
    try:
        size = os.fstat(fd).st_size
        pages = _mincore_pages(fd, size) if size > 0 else 0
    finally:
        os.close(fd)
    return pages * PAGE if pages >= 0 else 0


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
    def __init__(self, root: str, warm_dir: str, warm_up: Callable[[], None]) -> None:
        self.root = root
        self.warm_dir = warm_dir
        self.warm_up = warm_up
        self.disk = _device_of(root)
        self.reclaimed = False

    def evict(self) -> int:
        for path in store_files(self.root):
            drop_file_cache(path)
        self.reclaimed = reclaim_page_cache()
        self.warm_up()
        return resident_bytes(self.root, exclude=self.warm_dir)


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
