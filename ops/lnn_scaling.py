#!/usr/bin/env python
"""Measure how far ENN's add, posterior and draw times are from ln N scaling.

By default the measurement re-launches itself inside a transient systemd scope
limited to 1 CPU and 200 MB (RAM plus page cache, no swap), grows one disk-backed
model through N = 1, 3, 10, ... up to --num_obs (default 10^6), and prints one row per checkpoint followed by
the lnN shape fits (``SHAPE:``) and their per-checkpoint residuals (``RESID:``).

Shapes. Posterior and draw times (1,000 test points each) and the amortised add
time ``add_amort_s`` (cumulative add time / N) are each fitted to ``b0 + b1*lnN``.
Rows are added one observation per ``add`` call, as an optimizer adds them, so
the per-call cost is the same at every N (batching more rows per call as N grows
would make small N look expensive). Cumulative add time is the time spent in
``add`` plus the index sync at each checkpoint; opening the empty store is a
one-time cost reported as ``create_s``, and one untimed add on a throwaway store
(``prime_s``) runs first so that one-time process costs are not counted as adds.

Adds are paced to the disk (``--io-pace``, bytes/s; 0 disables): each add lasts
at least as long as the disk needs for the bytes the store moves during it (new
rows, plus index runs written and read by merges), as a compaction rate limiter
does. Without pacing the page cache absorbs that traffic until the store outgrows
the memory cap and add time then jumps to disk speed; with pacing adds pay their
disk cost from N = 1, so add time follows the store's bytes per row. An add that
moves 4 MiB or more also waits for the file system to write its dirty pages
back, so a burst of writes is paid by the add that made it rather than by a
later add that the kernel throttles.
Fits minimise the squared *log ratio* ln(measured / fit), because timings span
orders of magnitude and plain least squares would only fit the largest N; the log
ratio is symmetric and unbounded, so a checkpoint 1000x slower than the shape
counts as ln(1000) ~ 6.9 rather than saturating. All coefficients are constrained
to be >= 0 so that a decreasing or bent curve cannot pass as lnN. The reported
error is the RMS log ratio: 0.1 means the shape misses the measured times by
about 10%, 0.69 by a factor of 2, 2.3 by a factor of 10. ``RESID:`` lines give the
per-checkpoint log ratio (positive = slower than the shape). For contrast, each timing is also fitted to the
next-worse shape, ``b0 + b1*N``.
In each checkpoint row, ``*_lnN_err`` is the error of the fit to the checkpoints
measured so far, so a run stopped early still reports the shape error.

Each checkpoint refits ENN hyperparameters (fit time reported separately, not
included in add, posterior or draw time) so NRMSE and log-likelihood reflect a
tuned model. Test points are drawn from the same pattern as the data seen so far.

Two commands select the data pattern: ``uniform`` (rows uniform in [0,1]^D) and
``optimizer`` (rows converge toward an optimum). Both take ``--num_dim`` (default 10)
and ``--num_obs`` (default 1e6). Example: ``ops/lnn_scaling.py optimizer --num_obs 1e7``.

Run one pattern at a time. From N ~ 10^6 the index no longer fits in the 200 MB
cap and timings are disk-bound, so two concurrent runs on one disk slow each other.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import click

REPO_ROOT = Path(__file__).resolve().parents[1]


def ensure_repo_on_sys_path() -> None:
    for directory in (REPO_ROOT, REPO_ROOT / "src"):
        root = str(directory)
        if root not in sys.path:
            sys.path.insert(0, root)


def load_harness() -> ModuleType:
    ensure_repo_on_sys_path()
    return importlib.import_module("evals.harness.lnn_scaling")


harness = load_harness()
cgroup_caps = importlib.import_module("ops.cgroup")
DEFAULTS = harness.LnNConfig()
SCOPE_LIMITS = (
    f"{cgroup_caps.EVAL_CPUS} CPU, {cgroup_caps.EVAL_MEMORY_BYTES // 10**6} MB"
)


def inner_argv(pattern: str, options: dict[str, object]) -> list[str]:
    """Command that re-runs this script with the same options, without re-scoping."""
    argv = [sys.executable, str(Path(__file__).resolve()), pattern, "--no-cgroup"]
    for name, value in options.items():
        if value is None:
            continue
        flag = name if name in UNDERSCORE_FLAGS else name.replace("_", "-")
        if isinstance(value, bool):
            argv.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            argv += [f"--{flag}", str(value)]
    return argv


def run_in_cgroup(pattern: str, options: dict[str, object]) -> int:
    command = cgroup_caps.scope_command(
        inner_argv(pattern, options), env=cgroup_caps.SINGLE_THREAD_ENV
    )
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as exc:
        raise click.ClickException(f"cannot launch systemd-run: {exc}") from exc


def run_here(pattern: str, options: dict[str, object]) -> None:
    out, parent = options.pop("out"), options.pop("work_parent")
    max_n = options.pop("num_obs")
    config = harness.LnNConfig(pattern=pattern, max_n=max_n, **options)
    harness.run_lnn_scaling(config, out_path=out, parent=parent)


def run_pattern(pattern: str, cgroup: bool, options: dict[str, object]) -> None:
    if not cgroup:
        run_here(pattern, options)
        return
    status = run_in_cgroup(pattern, options)
    if status != 0:
        raise click.ClickException(f"scoped run failed (status {status})")


class CountType(click.ParamType):
    """Integer >= ``minimum`` (default 1) that may be written in scientific notation, e.g. 1e6."""

    name = "count"

    def __init__(self, minimum: int = 1) -> None:
        self.minimum = minimum

    def convert(self, value, param, ctx):
        if isinstance(value, int):
            return value
        try:
            number = float(value)
        except (TypeError, ValueError):
            self.fail(f"{value!r} is not a number", param, ctx)
        if not number.is_integer() or number < self.minimum:
            self.fail(f"{value!r} is not an integer >= {self.minimum}", param, ctx)
        return int(number)


UNDERSCORE_FLAGS = frozenset({"num_obs", "num_dim"})
SHARED_OPTIONS = (
    click.option(
        "--num_obs",
        "--num-obs",
        "num_obs",
        type=CountType(),
        default=DEFAULTS.max_n,
        show_default=True,
        help="Largest number of observations; checkpoints are 1, 3, 10, ... up to it. Accepts 1e6.",
    ),
    click.option(
        "--num_dim",
        "--num-dim",
        "num_dim",
        type=int,
        default=DEFAULTS.num_dim,
        show_default=True,
        help="Dimension D of each observation.",
    ),
    click.option("--num-test", type=int, default=DEFAULTS.num_test, show_default=True),
    click.option(
        "--num-draws", type=int, default=DEFAULTS.num_draws, show_default=True
    ),
    click.option("--seed", type=int, default=DEFAULTS.seed, show_default=True),
    click.option(
        "--weighting/--no-weighting",
        default=DEFAULTS.weighting,
        show_default=True,
        help="Auto metric learning (LNN vs LNN_unweighted).",
    ),
    click.option(
        "--cold-queries/--no-cold-queries",
        default=DEFAULTS.cold_queries,
        show_default=True,
        help="Make the store genuinely cold (page cache incl. mmapped pages reclaimed, code kept warm) before each timed posterior and draw batch.",
    ),
    click.option(
        "--cold-reps",
        type=int,
        default=DEFAULTS.cold_reps,
        show_default=True,
        help="Cold posterior+draw pairs per checkpoint (alternating order); times are medians.",
    ),
    click.option(
        "--io-pace",
        type=CountType(minimum=0),
        default=DEFAULTS.io_pace,
        show_default=True,
        help="Disk bandwidth in bytes/s that adds are paced to: each add lasts at least as long as the disk "
        "needs for the bytes the store reads and writes during it. 0 disables pacing. "
        "Default: sustained rate measured on this EBS volume (dd, O_DIRECT, 2 GB).",
    ),
    click.option(
        "--work-parent",
        default=None,
        help="Directory for the index (default $ENN_EVAL_WORK_PARENT or ~/.cache/enn_evals).",
    ),
    click.option("--out", default=None, help="Also write one JSON row per checkpoint."),
    click.option(
        "--cgroup/--no-cgroup",
        default=True,
        show_default=True,
        help=f"Run inside a {SCOPE_LIMITS} systemd scope. --no-cgroup runs in this process.",
    ),
)


def shared_options(command):
    for option in reversed(SHARED_OPTIONS):
        command = option(command)
    return command


@click.group()
def main() -> None:
    """Report amortised add time (cumulative add time / N), posterior and draw times, NRMSE and log-likelihood
    at each N checkpoint, and the RMS relative error of an lnN shape fit to each timing.
    """


@main.command()
@shared_options
def uniform(cgroup: bool, **options: object) -> None:
    """Rows uniform in [0,1]^D."""
    run_pattern("uniform", cgroup, options)


@main.command()
@shared_options
def optimizer(cgroup: bool, **options: object) -> None:
    """Rows converge toward an optimum, like an optimizer's trajectory."""
    run_pattern("optimizer", cgroup, options)


if __name__ == "__main__":
    main()
