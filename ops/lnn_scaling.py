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

Commands say *where* an experiment runs; the PATTERN argument says *what* data it
sees: ``uniform`` (rows uniform in [0,1]^D) or ``optimizer`` (rows converge toward
an optimum). Options are the same for both commands; ``--num-dim`` defaults to 10
and ``--num-obs`` to 1e6.

    ops/lnn_scaling.py local optimizer --num-obs 1e7              # this machine, scoped
    ops/lnn_scaling.py submit uniform optimizer --num-obs 1e3     # Modal, detached
    ops/lnn_scaling.py fetch RUN_ID                               # results so far

``local`` runs one experiment at a time. From N ~ 10^6 the index no longer fits in
the 200 MB cap and timings are disk-bound, so two concurrent local runs on one disk
slow each other. ``submit`` gives each experiment its own Modal container with the
same CPU and memory caps (see ``ops/lnn_scaling_modal.py``), so experiments do not
share a disk, and returns at once; ``status`` and ``fetch`` collect each
experiment's results whenever they are wanted.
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
    """Command that re-runs this experiment in this process's interpreter, without re-scoping."""
    argv = [sys.executable, str(Path(__file__).resolve())]
    argv += ["local", pattern, "--no-cgroup"]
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


def set_memory_limit_from_cgroup() -> None:
    """Let ennbo use the whole memory cap of this scope; its own default is half of it."""
    cap = cgroup_caps.read_cgroup_file("memory.max")
    if cap.isdigit():
        importlib.import_module("enn").set_memory_limit(int(cap))


def run_here(pattern: str, options: dict[str, object]) -> None:
    out, parent = options.pop("out"), options.pop("work_parent")
    max_n = options.pop("num_obs")
    config = harness.LnNConfig(pattern=pattern, max_n=max_n, **options)
    set_memory_limit_from_cgroup()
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
PATTERN_CHOICE = click.Choice(sorted(harness.PATTERN_KINDS))


def experiment_options(grid: bool) -> tuple:
    """Options shared by ``local`` and ``submit``.

    With ``grid`` (``submit``), --num-dim and --seed may be repeated, and every
    PATTERN x D x seed combination runs in its own container; rows go to the run's
    volume, so there is no --out.
    """
    repeat = " Repeat to run several, one container each." if grid else ""

    def per_experiment(*flags: str, dest: str, default: int, help: str):
        return click.option(
            *flags,
            dest,
            type=int,
            multiple=grid,
            default=(default,) if grid else default,
            show_default=True,
            help=help + repeat,
        )

    shared = (
        click.option(
            "--num_obs",
            "--num-obs",
            "num_obs",
            type=CountType(),
            default=DEFAULTS.max_n,
            show_default=True,
            help="Largest number of observations; checkpoints are 1, 3, 10, ... up to it. Accepts 1e6.",
        ),
        per_experiment(
            "--num_dim",
            "--num-dim",
            dest="num_dim",
            default=DEFAULTS.num_dim,
            help="Dimension D of each observation.",
        ),
        click.option(
            "--num-test", type=int, default=DEFAULTS.num_test, show_default=True
        ),
        click.option(
            "--num-draws", type=int, default=DEFAULTS.num_draws, show_default=True
        ),
        per_experiment("--seed", dest="seed", default=DEFAULTS.seed, help="Data seed."),
        click.option(
            "--weighting/--no-weighting",
            default=DEFAULTS.weighting,
            show_default=True,
            help="Auto metric learning (LNN vs LNN_unweighted).",
        ),
        click.option(
            "--backing-store",
            type=click.Choice(harness.BACKING_STORES),
            default=DEFAULTS.backing_store,
            show_default=True,
            help="Nearest-neighbour index: lsm (default, on disk), diskann (Microsoft DiskANN graph "
            "on disk; requires --no-weighting), flat (exact brute-force scan, in memory only) or hnsw "
            "(approximate graph search, in memory only).",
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
            "--cold-idle-s",
            "cold_idle_s",
            type=float,
            default=DEFAULTS.cold_idle_s,
            show_default=True,
            help="Seconds the disk is left idle after each eviction, before the timed cold batch, so every "
            "batch starts with the same device state. EBS refills its read burst within ~1 s of idle; "
            "without the gap, back-to-back cold batches run at the throttled ~2,700 IOPS floor.",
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
    )
    if grid:
        return shared
    out = click.option(
        "--out", default=None, help="Also write one JSON row per checkpoint."
    )
    return shared + (out,)


LOCAL_OPTIONS = (
    click.option(
        "--work-parent",
        default=None,
        help="Directory for the index (default $ENN_EVAL_WORK_PARENT or ~/.cache/enn_evals).",
    ),
    click.option(
        "--cgroup/--no-cgroup",
        default=True,
        show_default=True,
        help=f"Run inside a {SCOPE_LIMITS} systemd scope. --no-cgroup runs in this process.",
    ),
)


def experiment_command(name: str, *, local: bool):
    """Register ``name`` on ``main`` with the PATTERN argument(s) and the experiment options.

    ``local`` takes one PATTERN plus the options that only make sense on this machine;
    ``submit`` takes one or more PATTERNs and repeatable --num-dim and --seed.
    """
    pattern = (
        click.argument("pattern", type=PATTERN_CHOICE)
        if local
        else click.argument("patterns", nargs=-1, required=True, type=PATTERN_CHOICE)
    )
    options = experiment_options(grid=not local) + (LOCAL_OPTIONS if local else ())

    def register(command):
        for option in reversed(options):
            command = option(command)
        return main.command(name)(pattern(command))

    return register


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def main() -> None:
    """Measure how far ENN's add, posterior and draw times are from lnN scaling.

    Each experiment grows one disk-backed model through N = 1, 3, 10, ... up to
    --num-obs and reports, at each N, amortised add time, posterior and draw times,
    NRMSE and log-likelihood, then the error of an lnN shape fit to each timing.

    \b
    The command says WHERE an experiment runs; PATTERN says WHAT data it sees:
      local PATTERN       one experiment on this machine (1 CPU, 200 MB scope)
      submit PATTERN...   start experiments on Modal, one container each (same
                          caps), and return a RUN_ID without waiting
      status [RUN_ID]     state of each experiment (no RUN_ID: list runs)
      fetch RUN_ID        download every result available so far
    PATTERN is uniform (rows uniform in [0,1]^D) or optimizer (rows converge
    toward an optimum, like an optimizer's trajectory).

    \b
    Examples:
      ops/lnn_scaling.py local optimizer --num-obs 1e7
      ops/lnn_scaling.py submit uniform optimizer --num-obs 1e6 --seed 0 --seed 1
      ops/lnn_scaling.py status 20261207-231500-ab12
      ops/lnn_scaling.py fetch 20261207-231500-ab12   # results/lnn_scaling/RUN_ID/
      ops/lnn_scaling.py local -h     # options for one command
    """


@experiment_command("local", local=True)
def local_command(pattern: str, cgroup: bool, **options: object) -> None:
    """Run one experiment on this machine, in a 1 CPU, 200 MB scope.

    --no-cgroup runs it in this process instead.
    """
    run_pattern(pattern, cgroup, options)


@experiment_command("submit", local=False)
def submit_command(
    patterns: tuple[str, ...],
    num_dim: tuple[int, ...],
    seed: tuple[int, ...],
    **options: object,
) -> None:
    """Start experiments on Modal and print the RUN_ID; do not wait for them.

    Every PATTERN x --num-dim x --seed combination runs in its own container with
    1 CPU and the local scope's memory cap. Experiments are independent: use
    `status RUN_ID` and `fetch RUN_ID` at any time to see or download each
    experiment's rows and log, finished or not.
    """
    from ops import lnn_scaling_modal as runs

    experiments = runs.experiment_grid(patterns, num_dim, seed)
    run_id = runs.submit(experiments, options, click.echo)
    click.echo(f"RUN_ID {run_id}")
    click.echo(f"  ops/lnn_scaling.py status {run_id}")
    click.echo(f"  ops/lnn_scaling.py fetch {run_id}")


@main.command("status")
@click.argument("run_id", required=False)
def status_command(run_id: str | None) -> None:
    """Show each experiment's state, rows so far and peak memory (no RUN_ID: list runs)."""
    from ops import lnn_scaling_modal as runs

    volume = runs.results_volume()
    if run_id is None:
        click.echo("\n".join(runs.list_runs(volume)) or "no runs")
        return
    click.echo(runs.format_status(load_snapshots(runs, volume, run_id)))


@main.command("fetch")
@click.argument("run_id")
@click.option(
    "--dest",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory to download into (default results/lnn_scaling); files go to DEST/RUN_ID/EXPERIMENT/.",
)
def fetch_command(run_id: str, dest: Path | None) -> None:
    """Download the status, rows and log of every experiment, finished or not."""
    from ops import lnn_scaling_modal as runs

    volume = runs.results_volume()
    snapshots = load_snapshots(runs, volume, run_id)
    saved = runs.save_snapshots(snapshots, run_id, dest or runs.LOCAL_RUNS_DIR)
    click.echo(runs.format_status(snapshots))
    click.echo(
        f"{len(saved)} file(s) saved under {(dest or runs.LOCAL_RUNS_DIR) / run_id}"
    )


def load_snapshots(runs: ModuleType, volume, run_id: str) -> dict:
    try:
        return runs.run_snapshots(runs.volume_reader(volume), run_id, runs.call_state)
    except KeyError as exc:
        raise click.ClickException(str(exc.args[0])) from exc


if __name__ == "__main__":
    main()
