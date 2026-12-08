from __future__ import annotations

import asyncio
import subprocess
from collections.abc import Callable

from ops.evaluate import REPO_ROOT, eval_command
from ops.modal_runtime import MODAL_CPU, TIMEOUT_S, enn_image, format_result, run_all

__all__ = ["format_result", "run_all", "run_eval_captured", "run_on_modal"]

MODAL_MEMORY_MIB = 95


def run_eval_captured(eval_id: str) -> tuple[int, str]:
    """Run one eval in a subprocess; return its exit code and merged stdout/stderr."""
    proc = subprocess.run(
        eval_command(eval_id),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )
    return proc.returncode, proc.stdout


def _remote_runtime():
    """Construct Modal resources only when a remote run is requested."""
    import modal

    app = modal.App("enn-evals", image=enn_image(), include_source=False)
    remote = app.function(
        cpu=MODAL_CPU,
        memory=(MODAL_MEMORY_MIB, MODAL_MEMORY_MIB),
        timeout=TIMEOUT_S,
    )(run_eval_captured)
    return app, remote


def run_on_modal(names: list[str], echo: Callable[[str], None]) -> list[str]:
    echo(f"Running {len(names)} eval(s) on Modal as separate function calls...")
    app, remote = _remote_runtime()
    return asyncio.run(run_all(names, echo, remote.remote.aio, app.run()))
