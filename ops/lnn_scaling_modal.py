"""Run ``ops/lnn_scaling.py`` experiments on Modal as independent, detached calls.

``submit`` starts one container per experiment (PATTERN x D x seed) in a detached
app and returns a run id at once; the experiments keep running after the local
command exits. Each container runs exactly the local command (``lnn_scaling.py
local PATTERN --no-cgroup ...``) and writes its files to its own directory of the
Modal Volume ``VOLUME_NAME``, committing as each checkpoint row appears::

    RUN_ID/manifest.json              written by submit: experiments and call ids
    RUN_ID/EXPERIMENT/status.json     state, exit code, peak memory, times
    RUN_ID/EXPERIMENT/rows.jsonl      one JSON row per checkpoint
    RUN_ID/EXPERIMENT/log.txt         machine summary, then the experiment's output
    RUN_ID/EXPERIMENT/machine.json    machine spec and CPU check, before the run

``status`` and ``fetch`` read those files, so one experiment's results can be
collected (complete, or partial while it runs) without waiting for the others.

Caps (measured, see ``MEMORY_CAP_BYTES``, ``CONTAINER_MEMORY_MIB`` and
``ops/machine_spec.py``): the experiment process may use the local scope's memory
cap; a watchdog kills it when its resident memory exceeds the cap, and the status
file records its peak. The function requests and limits ``EVAL_CPUS`` (1) CPU.
Modal's docs count ``cpu`` in physical cores, and the container sees 2 CPUs, but
measured with busy workers ``cpu=(1, 1)`` runs at most one CPU at a time (the same
as the local 1-CPU scope; ``cpu=0.5`` halves single-thread speed). Pinning to one
CPU is accepted but ignored by gVisor, so it is not used. Every container checks the
limit by measurement before the experiment starts and refuses to run (state
``cpu_limit``) when more than one CPU runs at once.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import secrets
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

from ops.cgroup import EVAL_CPUS, EVAL_MEMORY_BYTES, SINGLE_THREAD_ENV
from ops.machine_spec import Spec, check_cpu_limit, machine_spec, summary_lines
from ops.modal_runtime import MODAL_CPU, REPO_ROOT, TIMEOUT_S, enn_image

APP_NAME = "enn-lnn-scaling"
VOLUME_NAME = "enn-lnn-scaling-runs"
VOLUME_MOUNT = "/runs"
LOCAL_RUNS_DIR = REPO_ROOT / "results" / "lnn_scaling"
MIB = 2**20

# What the cap counts, and why the container limit is larger (all measured on
# Modal; see the evidence log of 2026-12-07):
# - The experiment may use the local scope's cap, counted as the local cgroup
#   counts it: anonymous memory and mapped data files, but not shared-library code.
#   gVisor reports every mapped .so as fully resident (OpenBLAS alone ~83 MiB in
#   three copies, ~150 MiB of libraries in all); locally those pages are already in
#   the host's page cache and are not charged to the scope.
# - Modal's root disk keeps no page cache to charge (4 KiB random reads cost
#   ~1.3 ms right after a full read; read file data does not raise memory usage).
# - Modal's own runtime + Volume v2 + gVisor sentry uses ~70 MiB at small N and
#   can spike under heavy multi-GB I/O (at D=1000 N=1e6..3e6, 446 MiB containers
#   were OOM-killed with exit 137 while charged_rss stayed <= 150.3 MiB).
# The container limit is a backstop: cap + libraries + runtime headroom.
MEMORY_CAP_BYTES = EVAL_MEMORY_BYTES
SHARED_LIBRARY_MIB = 192
RUNTIME_OVERHEAD_MIB = 512
CONTAINER_MEMORY_MIB = (
    MEMORY_CAP_BYTES // MIB + SHARED_LIBRARY_MIB + RUNTIME_OVERHEAD_MIB
)
CONTAINER_MEMORY_USAGE = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
WATCH_INTERVAL_S = 0.25
COMMIT_INTERVAL_S = 5.0

MANIFEST = "manifest.json"
STATUS = "status.json"
ROWS = "rows.jsonl"
LOG = "log.txt"
MACHINE = "machine.json"
RESULT_FILES = (STATUS, ROWS, LOG, MACHINE)
UNFINISHED = ("submitted", "running")

Status = dict[str, object]
ReadFile = Callable[[str], bytes | None]


@dataclass(frozen=True)
class Experiment:
    """One container's work: a data pattern at one dimension and seed."""

    pattern: str
    num_dim: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.pattern}-d{self.num_dim}-s{self.seed}"

    def options(self, shared: dict[str, object]) -> dict[str, object]:
        return {**shared, "num_dim": self.num_dim, "seed": self.seed}


def experiment_grid(
    patterns: Iterable[str], num_dims: Iterable[int], seeds: Iterable[int]
) -> list[Experiment]:
    """Every PATTERN x D x seed combination, once each, in the order given."""
    grid = itertools.product(*(dict.fromkeys(v) for v in (patterns, num_dims, seeds)))
    return [Experiment(*combo) for combo in grid]


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def is_shared_library(mapping: str) -> bool:
    return ".so" in mapping.rsplit("/", 1)[-1]


def charged_rss(smaps: str) -> tuple[int, int]:
    """Resident bytes in ``/proc/PID/smaps`` text: ``(charged, total)``.

    ``charged`` leaves out shared-library mappings (see ``MEMORY_CAP_BYTES``).
    """
    charged = total = 0
    library = False
    for line in smaps.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "Rss:":
            kib = int(fields[1]) * 1024
            total += kib
            charged += 0 if library else kib
        elif "-" in fields[0] and not fields[0].endswith(":"):
            library = len(fields) > 5 and is_shared_library(fields[-1])
    return charged, total


def process_rss_bytes(pid: int) -> tuple[int, int]:
    """``charged_rss`` of a running process; ``(0, 0)`` once it is gone."""
    try:
        smaps = Path(f"/proc/{pid}/smaps").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, 0
    return charged_rss(smaps)


def container_usage_bytes() -> int | None:
    try:
        return int(CONTAINER_MEMORY_USAGE.read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None


class MemoryWatch:
    """Poll a process's charged memory; kill it once it exceeds ``cap_bytes``.

    Also tracks peaks of the charged and total resident memory and of the whole
    container, so a status file shows how close each run came to its caps.
    """

    def __init__(self, proc: subprocess.Popen, cap_bytes: int) -> None:
        self.proc, self.cap_bytes = proc, cap_bytes
        self.peaks = {"charged": 0, "rss": 0, "container": 0}
        self.exceeded = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def sample(self) -> None:
        charged, rss = process_rss_bytes(self.proc.pid)
        usage = container_usage_bytes() or 0
        for key, value in (("charged", charged), ("rss", rss), ("container", usage)):
            self.peaks[key] = max(self.peaks[key], value)
        if charged > self.cap_bytes and not self.exceeded:
            self.exceeded = True
            self.proc.kill()

    def peak_mib(self) -> dict[str, float]:
        return {f"peak_{key}_mib": value / MIB for key, value in self.peaks.items()}

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(WATCH_INTERVAL_S)


class Committer:
    """Make volume writes visible to readers, at most every ``interval`` seconds."""

    def __init__(self, commit: Callable[[], None], interval: float) -> None:
        self.commit, self.interval, self.last = commit, interval, time.monotonic()

    def maybe(self) -> None:
        if time.monotonic() - self.last >= self.interval:
            self.now()

    def now(self) -> None:
        self.commit()
        self.last = time.monotonic()


def write_json(path: Path, data: object) -> None:
    """Replace ``path`` atomically, so a volume commit never captures half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def complete_lines(data: bytes | None) -> bytes | None:
    """``data`` up to its last newline: a commit may capture a row half written."""
    if data is None:
        return None
    return data[: data.rfind(b"\n") + 1]


def record_machine(out_dir: Path, log: io.TextIOBase) -> Spec:
    """Save the machine spec and CPU check, and write their summary to the log."""
    spec = machine_spec(disk_paths=("/", "/tmp", VOLUME_MOUNT))
    spec["cpu_check"] = check_cpu_limit(REPO_ROOT, EVAL_CPUS)
    write_json(out_dir / MACHINE, spec)
    for line in summary_lines(spec):
        print(line, flush=True)
        log.write(line + "\n")
    log.flush()
    return spec


def cpu_fields(spec: Spec) -> Status:
    """The CPU check's verdict, as status fields."""
    check = spec["cpu_check"]
    return {
        "cpus_in_use": max(m["cpus_in_use"] for m in check["measured"]),
        "cpu_violations": check["violations"],
    }


def final_state(rc: int, exceeded: bool) -> str:
    if exceeded:
        return "memory_cap"
    return "ok" if rc == 0 else "failed"


def run_watched(argv: list[str], log: io.TextIOBase, committer: Committer) -> Status:
    """Run ``argv`` under the memory watchdog, copying its output to ``log``."""
    env = {**os.environ, **SINGLE_THREAD_ENV}
    with (
        subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(REPO_ROOT),
            env=env,
        ) as proc,
        MemoryWatch(proc, MEMORY_CAP_BYTES) as watch,
    ):
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            committer.maybe()
        rc = proc.wait()
    return {"state": final_state(rc, watch.exceeded), "rc": rc, **watch.peak_mib()}


def run_experiment(
    run_id: str,
    experiment: Experiment,
    options: dict[str, object],
    root: Path,
    commit: Callable[[], None],
) -> Status:
    """Run one experiment, writing status, rows, log and machine spec under ``root/run_id/name``.

    The machine spec and CPU check come first; the experiment runs only if the
    container holds the CPU limit (state ``cpu_limit`` otherwise).
    """
    from ops.lnn_scaling import inner_argv

    out_dir = root / run_id / experiment.name
    out_dir.mkdir(parents=True, exist_ok=True)
    status: Status = {
        "run_id": run_id,
        **asdict(experiment),
        "num_obs": options.get("num_obs"),
        "state": "running",
        "started_at": time.time(),
        "memory_cap_mib": MEMORY_CAP_BYTES / MIB,
        "cpu_limit": EVAL_CPUS,
    }
    write_json(out_dir / STATUS, status)
    committer = Committer(commit, COMMIT_INTERVAL_S)
    committer.now()
    argv = inner_argv(experiment.pattern, experiment.options(options))
    argv += ["--out", str(out_dir / ROWS)]
    with open(out_dir / LOG, "w", encoding="utf-8") as log:
        status.update(cpu_fields(record_machine(out_dir, log)))
        committer.now()
        if status["cpu_violations"]:
            status["state"] = "cpu_limit"
        else:
            status.update(run_watched(argv, log, committer))
    status["finished_at"] = time.time()
    status["elapsed_s"] = status["finished_at"] - status["started_at"]
    write_json(out_dir / STATUS, status)
    committer.now()
    return status


def run_remote(run_id: str, fields: dict[str, object], options: dict) -> Status:
    """Body of the Modal function: run one experiment on the mounted volume."""
    import modal

    volume = modal.Volume.from_name(VOLUME_NAME)
    return run_experiment(
        run_id, Experiment(**fields), options, Path(VOLUME_MOUNT), volume.commit
    )


def results_volume():
    import modal

    return modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _remote_runtime():
    """Construct Modal resources only when a remote run is requested."""
    import modal

    volume = results_volume()
    app = modal.App(APP_NAME, image=enn_image(), include_source=False)
    remote = app.function(
        cpu=MODAL_CPU,
        memory=(CONTAINER_MEMORY_MIB, CONTAINER_MEMORY_MIB),
        timeout=TIMEOUT_S,
        volumes={VOLUME_MOUNT: volume},
        retries=0,
        single_use_containers=True,
        nonpreemptible=True,
    )(run_remote)
    return app, remote, volume


def build_manifest(
    run_id: str,
    experiments: list[Experiment],
    options: dict[str, object],
    call_ids: list[str],
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "submitted_at": time.time(),
        "options": options,
        "experiments": {
            e.name: {**asdict(e), "call_id": call_id}
            for e, call_id in zip(experiments, call_ids, strict=True)
        },
    }


def submit(
    experiments: list[Experiment],
    options: dict[str, object],
    echo: Callable[[str], None],
) -> str:
    """Start every experiment in a detached app and return the run id without waiting."""
    import modal

    run_id = new_run_id()
    echo(
        f"Submitting run {run_id}: {len(experiments)} experiment(s), one container each "
        f"({EVAL_CPUS} CPU, experiment memory cap {MEMORY_CAP_BYTES // MIB} MiB)"
    )
    app, remote, volume = _remote_runtime()
    with modal.enable_output(), app.run(detach=True):
        calls = [remote.spawn(run_id, asdict(e), options) for e in experiments]
    manifest = build_manifest(
        run_id, experiments, options, [c.object_id for c in calls]
    )
    data = json.dumps(manifest, indent=1).encode()
    with volume.batch_upload() as upload:
        upload.put_file(io.BytesIO(data), f"/{run_id}/{MANIFEST}")
    local = LOCAL_RUNS_DIR / run_id
    local.mkdir(parents=True, exist_ok=True)
    (local / MANIFEST).write_bytes(data)
    return run_id


def call_state(call_id: str) -> Status | None:
    """Final status returned by a finished call; None while it is queued or running.

    A call whose container died (for example killed at the container memory limit)
    has no status file to report it, so its exception becomes the state.
    """
    import modal

    try:
        return modal.FunctionCall.from_id(call_id).get(timeout=0)
    except TimeoutError:
        return None
    except Exception as exc:  # noqa: BLE001
        return {"state": "crashed", "error": f"{type(exc).__name__}: {exc}"}


@dataclass
class Snapshot:
    """One experiment's files as read at one moment, and the status derived from them.

    ``status`` and ``fetch`` show and save the same snapshot, so a row that lands
    between reads cannot make the table disagree with the saved files.
    """

    files: dict[str, bytes]
    status: Status


def read_snapshot(
    read: ReadFile,
    exp_dir: str,
    call_id: str,
    check_call: Callable[[str], Status | None],
) -> Snapshot:
    """Read status first, then rows and log, so a finished status implies complete rows.

    While the status file says unfinished, the call's own outcome (finished or
    crashed) overrides it.
    """
    files = {name: read(f"{exp_dir}/{name}") for name in RESULT_FILES}
    files[ROWS] = complete_lines(files[ROWS])
    status = json.loads(files[STATUS]) if files[STATUS] else {"state": "submitted"}
    if status.get("state") in UNFINISHED:
        status = {**status, **(check_call(call_id) or {})}
    lines = (files[ROWS] or b"").decode("utf-8").splitlines()
    status["rows"] = len(lines)
    status["last_n"] = json.loads(lines[-1]).get("n") if lines else None
    files[STATUS] = json.dumps(status, indent=1).encode() + b"\n"
    return Snapshot({k: v for k, v in files.items() if v is not None}, status)


def run_snapshots(
    read: ReadFile, run_id: str, check_call: Callable[[str], Status | None]
) -> dict[str, Snapshot]:
    manifest = read(f"{run_id}/{MANIFEST}")
    if manifest is None:
        raise KeyError(f"no run {run_id!r} in volume {VOLUME_NAME}")
    experiments = json.loads(manifest)["experiments"]
    return {
        name: read_snapshot(read, f"{run_id}/{name}", spec["call_id"], check_call)
        for name, spec in experiments.items()
    }


def format_status(snapshots: dict[str, Snapshot]) -> str:
    """One line per experiment; ``cpus`` is the measured CPUs in use at once (limit 1)."""
    width = max(len(name) for name in snapshots)
    lines = [
        f"{'experiment':<{width}}  {'state':<10}  rows  {'last_n':>8}  peak_mib  cpus"
    ]
    for name, snap in snapshots.items():
        s = snap.status
        peak, last_n = s.get("peak_charged_mib"), s.get("last_n")
        cpus = s.get("cpus_in_use")
        lines.append(
            f"{name:<{width}}  {s.get('state'):<10}  {s['rows']:>4}  "
            f"{'-' if last_n is None else int(last_n):>8}  "
            f"{'-' if peak is None else f'{peak:.0f}':>8}  "
            f"{'-' if cpus is None else f'{cpus:.2f}':>4}"
        )
    return "\n".join(lines)


def save_snapshots(
    snapshots: dict[str, Snapshot], run_id: str, dest: Path
) -> list[Path]:
    """Write every snapshot's files to ``dest/run_id/EXPERIMENT/``; return the paths."""
    saved = []
    for name, snap in snapshots.items():
        exp_dir = dest / run_id / name
        exp_dir.mkdir(parents=True, exist_ok=True)
        for file_name, data in snap.files.items():
            (exp_dir / file_name).write_bytes(data)
            saved.append(exp_dir / file_name)
    return saved


def volume_reader(volume) -> ReadFile:
    """``read(path)`` for a Modal Volume: the file's bytes, or None if it does not exist."""

    def read(path: str) -> bytes | None:
        try:
            return b"".join(volume.read_file(path))
        except FileNotFoundError:
            return None

    return read


def list_runs(volume) -> list[str]:
    return sorted(entry.path.strip("/") for entry in volume.listdir("/"))
