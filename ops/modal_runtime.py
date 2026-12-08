"""Shared pieces for running repo code on Modal: the container image and result fan-in.

Only :func:`enn_image` imports ``modal``; everything else runs without it, so local
code and tests can use the helpers without a Modal installation.
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path

from ops.cgroup import EVAL_CPUS

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/root"
TIMEOUT_S = 24 * 3600
COPIED_DIRS = ("src", "evals", "ops")
_IGNORE = ["**/__pycache__", "**/*.pyc"]
# Modal's ``cpu=(request, limit)``. The limit is what caps the container: measured
# 2026-12-07, ``cpu=1`` alone gave a cgroup quota of 17 CPUs and 2 CPUs in use at
# once, while ``cpu=(1, 1)`` gave a quota of 1 and one CPU in use at once.
MODAL_CPU = (EVAL_CPUS, EVAL_CPUS)

EvalResult = tuple[str, int, str]
RemoteCall = Callable[[str], Awaitable[tuple[int, str]]]


def local_python_version() -> str:
    """The image must run the interpreter the Rust extension was built for (e.g. cpython-313)."""
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def enn_image():
    """Debian image with the repo's ``src``, ``evals`` and ``ops`` on ``PYTHONPATH``.

    The locally built ``enn.enn_rust`` extension is copied with ``src``; it needs
    glibc >= 2.28 and ``libopenblas.so.0``, which the apt packages provide.
    """
    import modal

    image = (
        modal.Image.debian_slim(python_version=local_python_version())
        .apt_install("libgomp1", "libopenblas0", "libblas3", "liblapack3")
        .pip_install(
            "numpy==2.4.6",
            "scipy==1.17.1",
            "click==8.4.2",
            "nds==0.4.3",
        )
        .env({"PYTHONPATH": f"{REMOTE_ROOT}{os.pathsep}{REMOTE_ROOT}/src"})
    )
    for name in COPIED_DIRS:
        image = image.add_local_dir(
            REPO_ROOT / name, f"{REMOTE_ROOT}/{name}", ignore=_IGNORE
        )
    return image


async def _call_one(call: RemoteCall, key: str) -> EvalResult:
    try:
        rc, output = await call(key)
    except Exception as exc:  # noqa: BLE001
        return key, 1, f"{type(exc).__name__}: {exc}\n"
    return key, rc, output


async def iter_completed(
    call: RemoteCall, names: list[str]
) -> AsyncIterator[EvalResult]:
    """Start one call per name; yield each result as soon as its call finishes."""
    for fut in asyncio.as_completed([_call_one(call, name) for name in names]):
        yield await fut


def format_result(key: str, rc: int, output: str) -> str:
    status = "ok" if rc == 0 else f"FAILED rc={rc}"
    body = output if output.endswith("\n") or not output else output + "\n"
    return f"===== {key} ({status}) =====\n{body}===== end {key} ====="


async def run_all(
    names: list[str],
    echo: Callable[[str], None],
    call: RemoteCall,
    context: AbstractAsyncContextManager[object],
) -> list[str]:
    """Echo each call's full output once it completes; return the names that failed."""
    failed: list[str] = []
    async with context:
        async for key, rc, output in iter_completed(call, names):
            echo(format_result(key, rc, output))
            if rc != 0:
                failed.append(key)
    return failed
