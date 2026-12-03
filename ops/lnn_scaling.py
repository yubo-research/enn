#!/usr/bin/env python
"""Measure how far ENN's add, posterior and draw times are from ln N scaling.

By default the measurement re-launches itself inside a transient systemd scope
limited to 1 CPU and 200 MB (RAM plus page cache, no swap), grows one disk-backed
model through N = 1, 3, 10, ..., 10^8, and prints one row per checkpoint followed by
the lnN shape fits (``SHAPE:``) and their per-checkpoint residuals (``RESID:``).

Shapes. Posterior and draw times (1,000 test points each) are fitted to
``b0 + b1*lnN``. Per-row add cost of ``a + b*ln n`` sums to roughly
``a*N + b*N*lnN``, so cumulative add time is fitted to ``b0 + b1*N + b2*N*lnN``.
Fits minimise the squared *log ratio* ln(measured / fit), because timings span
orders of magnitude and plain least squares would only fit the largest N; the log
ratio is symmetric and unbounded, so a checkpoint 1000x slower than the shape
counts as ln(1000) ~ 6.9 rather than saturating. All coefficients are constrained
to be >= 0 so that a decreasing or bent curve cannot pass as lnN. The reported
error is the RMS log ratio: 0.1 means the shape misses the measured times by
about 10%, 0.69 by a factor of 2, 2.3 by a factor of 10. ``RESID:`` lines give the
per-checkpoint log ratio (positive = slower than the shape). For contrast, each timing is also fitted to the
next-worse shape (``b0 + b1*N`` per query, ``b0 + b1*N + b2*N^2`` cumulative).
In each checkpoint row, ``*_lnN_err`` is the error of the fit to the checkpoints
measured so far, so a run stopped early still reports the shape error.

Each checkpoint refits ENN hyperparameters (fit time reported separately, not
included in add, posterior or draw time) so NRMSE and log-likelihood reflect a
tuned model. Test points are drawn from the same pattern as the data seen so far.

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


def inner_argv(options: dict[str, object]) -> list[str]:
    """Command that re-runs this script with the same options, without re-scoping."""
    argv = [sys.executable, str(Path(__file__).resolve()), "--no-cgroup"]
    for name, value in options.items():
        if value is None:
            continue
        flag = name.replace("_", "-")
        if isinstance(value, bool):
            argv.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            argv += [f"--{flag}", str(value)]
    return argv


def run_in_cgroup(options: dict[str, object]) -> int:
    command = cgroup_caps.scope_command(
        inner_argv(options), env=cgroup_caps.SINGLE_THREAD_ENV
    )
    try:
        return subprocess.run(command, check=False).returncode
    except OSError as exc:
        raise click.ClickException(f"cannot launch systemd-run: {exc}") from exc


def run_here(options: dict[str, object]) -> None:
    out, parent = options.pop("out"), options.pop("work_parent")
    harness.run_lnn_scaling(harness.LnNConfig(**options), out_path=out, parent=parent)


@click.command()
@click.option(
    "--pattern",
    type=click.Choice(sorted(harness.PATTERN_KINDS)),
    default=DEFAULTS.pattern,
    show_default=True,
    help="uniform: rows uniform in [0,1]^D. optimizer: rows converge toward an optimum.",
)
@click.option("--max-n", type=int, default=DEFAULTS.max_n, show_default=True)
@click.option("--num-test", type=int, default=DEFAULTS.num_test, show_default=True)
@click.option("--num-draws", type=int, default=DEFAULTS.num_draws, show_default=True)
@click.option("--num-dim", type=int, default=DEFAULTS.num_dim, show_default=True)
@click.option("--seed", type=int, default=DEFAULTS.seed, show_default=True)
@click.option(
    "--store",
    type=click.Choice(harness.STORES),
    default=DEFAULTS.store,
    show_default=True,
    help="OLOGN: bpann_disk_auto (default). LNN: single-pass fan-in-8 LSM k-d store. O1/O1F: ennbo o1 stores.",
)
@click.option(
    "--o1-kind",
    type=click.Choice(harness.O1_KINDS),
    default=DEFAULTS.o1_kind,
    show_default=True,
    help="Index inside an O1F store (graph = cluster-block graph, lsm = O1L, hlsm = O1E).",
)
@click.option(
    "--weighting/--no-weighting",
    default=DEFAULTS.weighting,
    show_default=True,
    help="Auto metric learning for OLOGN (bpann_disk_auto vs bpann_disk).",
)
@click.option(
    "--cold-queries/--no-cold-queries",
    default=DEFAULTS.cold_queries,
    show_default=True,
    help="Make the store genuinely cold (page cache incl. mmapped pages reclaimed, code kept warm) before each timed posterior and draw batch.",
)
@click.option(
    "--cold-reps",
    type=int,
    default=DEFAULTS.cold_reps,
    show_default=True,
    help="Cold posterior+draw pairs per checkpoint (alternating order); times are medians.",
)
@click.option(
    "--work-parent",
    default=None,
    help="Directory for the index (default $ENN_EVAL_WORK_PARENT or ~/.cache/enn_evals).",
)
@click.option("--out", default=None, help="Also write one JSON row per checkpoint.")
@click.option(
    "--cgroup/--no-cgroup",
    default=True,
    show_default=True,
    help=f"Run inside a {SCOPE_LIMITS} systemd scope. --no-cgroup runs in this process.",
)
def main(cgroup: bool, **options: object) -> None:
    """Report cumulative add time, posterior and draw times, NRMSE and log-likelihood
    at each N checkpoint, and the RMS relative error of an lnN shape fit to each timing.
    """
    if not cgroup:
        run_here(options)
        return
    status = run_in_cgroup(options)
    if status != 0:
        raise click.ClickException(f"scoped run failed (status {status})")


if __name__ == "__main__":
    main()
