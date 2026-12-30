from __future__ import annotations

import contextlib
import json
import os
import resource
import time
from dataclasses import asdict, dataclass
from typing import TextIO

import numpy as np

from enn._rust import metric_snapshot, set_config_path
from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_fitter import ENNStatefulFitter
from enn.enn.mbpann import MBPANNMetric
from evals.harness.cold_cache import CallProbe, ColdStore
from evals.harness.measure import (
    IO_KEYS,
    fs_type,
    io_counters,
    io_delta,
    work_parent,
)
from evals.harness.metric_12d import NUM_FIT_CANDIDATES, NUM_FIT_SAMPLES, K
from evals.harness.metrics import format_directed, format_plain, gaussian_loglik, rmse
from evals.harness.scaling_fit import ShapeFit, shape_fit
from evals.harness.work_dirs import scoped_work_dir
from evals.harness.workloads import Workload, queries, rows
from ops.cgroup import cgroup_limits, cgroup_mib, cgroup_stall_seconds, cgroup_stat_mib
from ops.stress import DRAW_FLAGS, STRESS_QUERY_N

MODEL = "LNN"
RESERVOIR_CAPACITY = 3000
PATTERN_KINDS = {"uniform": "uniform", "optimizer": "trajectory"}
GRID_MAX_N = 10**9
DEFAULT_MAX_N = 10**6
N_GRID: tuple[int, ...] = tuple(
    m * 10**e for e in range(10) for m in (1, 3) if m * 10**e <= GRID_MAX_N
)
DEFAULT_NUM_DIM = 10
DEFAULT_NUM_DRAWS = 10
WORK_DIR_PREFIX = "enn_lnn_scaling_"
WARM_DIR = "warmup"
PRIME_DIR = "prime"
PRIME_ROWS = 2
WARM_SEED = 7919
WARM_ROWS = 2000
DEFAULT_COLD_REPS = 7
DEFAULT_COLD_IDLE_S = 3.0
DEFAULT_IO_PACE_BYTES_PER_S = 125_000_000
STORE_CONFIG_FILE = "ennbo_store.toml"
TIME_KEYS = ("s", "dev_read_ios", "dev_ms_per_read", "major_faults")
LNN_SHAPES: dict[str, tuple[str, ...]] = {
    "add_amort_s": ("lnN",),
    "add_store_amort_s": ("lnN",),
    "post_s": ("lnN",),
    "draw_s": ("lnN",),
}
LINEAR_SHAPES: dict[str, tuple[str, ...]] = {
    "add_amort_s": ("N",),
    "add_store_amort_s": ("N",),
    "post_s": ("N",),
    "draw_s": ("N",),
}
LARGER_METRICS = frozenset({"loglik"})
DECADE_METRICS = (
    "add_row_s",
    "add_row_user_s",
    "add_row_sys_s",
    "add_row_io_stall_s",
    "post_s",
    "draw_s",
    "add_per_row_read_bytes",
    "add_per_row_write_bytes",
    "query_per_point_read_bytes",
    "post_per_point_dev_read_ios",
)
TERM_LABELS = {"lnN": "lnN", "N": "N", "N2": "N^2", "NlnN": "N*lnN"}


BACKING_STORES = ("lsm", "diskann", "flat")
IN_MEMORY_STORES = frozenset({"flat"})


@dataclass(frozen=True)
class LnNConfig:
    pattern: str = "uniform"
    max_n: int = DEFAULT_MAX_N
    num_dim: int = DEFAULT_NUM_DIM
    num_test: int = STRESS_QUERY_N
    num_draws: int = DEFAULT_NUM_DRAWS
    k: int = K
    num_fit_candidates: int = NUM_FIT_CANDIDATES
    num_fit_samples: int = NUM_FIT_SAMPLES
    seed: int = 0
    weighting: bool = True
    cold_queries: bool = False
    cold_reps: int = DEFAULT_COLD_REPS
    cold_idle_s: float = DEFAULT_COLD_IDLE_S
    io_pace: int = DEFAULT_IO_PACE_BYTES_PER_S
    backing_store: str = "lsm"

    def __post_init__(self) -> None:
        if self.pattern not in PATTERN_KINDS:
            raise ValueError(f"pattern must be one of {sorted(PATTERN_KINDS)}")
        if min(self.max_n, self.num_test, self.num_draws, self.k, self.cold_reps) < 1:
            raise ValueError("max_n, num_test, num_draws, k and cold_reps must be >= 1")
        if self.io_pace < 0:
            raise ValueError("io_pace must be >= 0 (0 disables pacing)")
        if self.cold_idle_s < 0:
            raise ValueError("cold_idle_s must be >= 0")
        if self.backing_store not in BACKING_STORES:
            raise ValueError(f"backing_store must be one of {BACKING_STORES}")

    @property
    def n_grid(self) -> tuple[int, ...]:
        return tuple(n for n in N_GRID if n <= self.max_n)

    @property
    def model_name(self) -> str:
        name = MODEL if self.weighting else f"{MODEL}_unweighted"
        return name if self.backing_store == "lsm" else f"{name}_{self.backing_store}"

    @property
    def workload(self) -> Workload:
        kind = PATTERN_KINDS[self.pattern]
        return Workload(kind=kind, num_dim=self.num_dim, seed=self.seed)


@contextlib.contextmanager
def store_tuning(work_dir: str, io_pace: int):
    path = os.path.join(work_dir, STORE_CONFIG_FILE)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"[bpann]\nio_pace_bytes_per_s = {int(io_pace)}\n")
    set_config_path(path)
    try:
        yield
    finally:
        set_config_path(None)


def time_counters() -> dict[str, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    stalls = {f"{k}_stall_s": v for k, v in cgroup_stall_seconds().items()}
    return {"user_s": usage.ru_utime, "sys_s": usage.ru_stime, **stalls}


class LnNRun:
    def __init__(self, config: LnNConfig, work_dir: str) -> None:
        self.config = config
        self.work_dir = work_dir
        self.model = None
        self.add_cum_s = 0.0
        self.metric_cum_s = 0.0
        self.create_s = 0.0
        self.prime_s = 0.0
        seed = int(np.random.default_rng(config.seed + 1).integers(2**63 - 1))
        self.fitter = ENNStatefulFitter(k=config.k, seed=seed)
        self.params = None
        self.cold = (
            ColdStore(
                work_dir,
                os.path.join(work_dir, WARM_DIR),
                self.warm_up,
                config.cold_idle_s,
            )
            if config.cold_queries
            else None
        )
        self.warm_model = None

    def model_dir(self, parent: str) -> str | None:
        if self.config.backing_store in IN_MEMORY_STORES:
            return None
        path = os.path.join(parent, self.config.model_name)
        os.makedirs(path, exist_ok=True)
        return path

    def build(self, x: np.ndarray, y: np.ndarray, parent: str | None = None):
        parent = parent or self.work_dir
        model_dir = self.model_dir(parent)
        with store_tuning(parent, self.config.io_pace):
            model = EpistemicNearestNeighbors(
                x,
                y,
                work_dir=model_dir,
                weighting=self.config.weighting,
                backing_store=self.config.backing_store,
            )
        if self.config.weighting:
            MBPANNMetric(
                model,
                reservoir_capacity=max(RESERVOIR_CAPACITY, len(x)),
            )
        return model

    def num_rows(self) -> int:
        return 0 if self.model is None else len(self.model)

    def prime(self, x: np.ndarray, y: np.ndarray) -> None:
        t0 = time.perf_counter()
        parent = os.path.join(self.work_dir, PRIME_DIR)
        os.makedirs(parent, exist_ok=True)
        throwaway = self.build(x[:0], y[:0], parent)
        throwaway.add(x[:PRIME_ROWS], y[:PRIME_ROWS])
        throwaway.ensure_index_sync()
        self.prime_s = time.perf_counter() - t0

    def create(self, x: np.ndarray, y: np.ndarray) -> None:
        self.prime(x, y)
        t0 = time.perf_counter()
        self.model = self.build(x[:0], y[:0])
        self.create_s = time.perf_counter() - t0

    def refit_seconds(self) -> float:
        snap = None if self.model is None else metric_snapshot(self.model.rust_backend)
        return 0.0 if snap is None else snap.refit_seconds

    def add_one_at_a_time(self, x: np.ndarray, y: np.ndarray) -> None:
        add = self.model.add
        for i in range(len(x)):
            add(x[i : i + 1], y[i : i + 1])

    def add_to(self, n: int) -> tuple[float, dict[str, float]]:
        elapsed, spent = 0.0, dict.fromkeys(time_counters(), 0.0)
        refit0 = self.refit_seconds()

        def timed(step) -> None:
            nonlocal elapsed
            c0, t0 = time_counters(), time.perf_counter()
            step()
            elapsed += time.perf_counter() - t0
            for k, v in time_counters().items():
                spent[k] += v - c0[k]

        for _, x, y in rows(self.config.workload, self.num_rows(), n):
            if self.model is None:
                self.create(x, y)
            timed(lambda x=x, y=y: self.add_one_at_a_time(x, y))
        timed(lambda: self.model.ensure_index_sync())
        self.add_cum_s += elapsed
        self.metric_cum_s += self.refit_seconds() - refit0
        return elapsed, spent

    def fit(self):
        t0 = time.perf_counter()
        params = self.fitter.ask(
            self.model,
            num_fit_candidates=self.config.num_fit_candidates,
            num_fit_samples=self.config.num_fit_samples,
            affine_calibrate=True,
        )
        return params, time.perf_counter() - t0

    def warm_up(self) -> None:
        if self.warm_model is None:
            warm = Workload(kind="uniform", num_dim=self.config.num_dim, seed=WARM_SEED)
            _, x, y = next(rows(warm, 0, WARM_ROWS))
            parent = os.path.join(self.work_dir, WARM_DIR)
            os.makedirs(parent, exist_ok=True)
            self.warm_model = self.build(x, y, parent)
        x, _ = queries(self.config.workload, 1, self.config.num_test, "data", 0)
        self.call(self.warm_model, "post", x)
        self.call(self.warm_model, "draw", x)

    def call(self, model, kind: str, x: np.ndarray):
        if kind == "post":
            return model.posterior(x, params=self.params, flags=DRAW_FLAGS)
        return model.posterior_function_draw(
            x,
            params=self.params,
            function_seeds=list(range(self.config.num_draws)),
            flags=DRAW_FLAGS,
        )

    def timed_call(self, kind: str, x: np.ndarray) -> tuple[object, dict[str, float]]:
        probe = CallProbe(self.cold)
        probe.start()
        io0, t0 = io_counters(), time.perf_counter()
        out = self.call(self.model, kind, x)
        elapsed = time.perf_counter() - t0
        stats = io_delta(io0, io_counters(), self.config.num_test, f"{kind}_per_point")
        return out, {f"{kind}_s": elapsed, **stats, **probe.finish(kind)}

    def warm_times(self, x: np.ndarray) -> dict[str, float]:
        out = {}
        for kind in ("post", "draw"):
            t0 = time.perf_counter()
            self.call(self.model, kind, x)
            out[f"{kind}_warm_s"] = time.perf_counter() - t0
        return out

    def call_pairs(self, x: np.ndarray) -> tuple[object, list[dict[str, float]]]:
        reps = self.config.cold_reps if self.cold else 1
        post, stats = None, []
        for rep in range(reps):
            order = ("post", "draw") if rep % 2 == 0 else ("draw", "post")
            pair: dict[str, float] = {}
            for kind in order:
                out, st = self.timed_call(kind, x)
                post = out if kind == "post" and post is None else post
                pair.update(st)
            stats.append(pair)
        return post, stats

    def query(self, params) -> dict[str, float]:
        cfg = self.config
        self.params = params
        x, y = queries(cfg.workload, self.num_rows(), cfg.num_test, "data", cfg.seed)
        cached = self.cold.snapshot() if self.cold else {}
        post, pairs = self.call_pairs(x)
        warm = self.warm_times(x) if self.cold else {}
        if self.cold:
            self.cold.restore(cached)
        merged = dict(pairs[0])
        for kind in ("post", "draw"):
            merged[f"{kind}_first_s"] = pairs[0][f"{kind}_s"]
            for key in TIME_KEYS:
                name = f"{kind}_{key}"
                merged[name] = float(np.median([p[name] for p in pairs]))
            merged[f"{kind}_per_point_dev_read_ios"] = (
                merged[f"{kind}_dev_read_ios"] / cfg.num_test
            )
        query_io = {
            f"query_per_point_{k}": merged[f"post_per_point_{k}"]
            + merged[f"draw_per_point_{k}"]
            for k in IO_KEYS
        }
        return {
            **merged,
            **query_io,
            **warm,
            "nrmse": rmse(y, post.mu) / float(np.std(y)),
            "loglik": gaussian_loglik(y, post.mu, post.se),
        }

    def checkpoint(self, n: int) -> dict[str, float]:
        n_before, io0 = self.num_rows(), io_counters()
        add_s, add_spent = self.add_to(n)
        added = max(n - n_before, 1)
        add_io = io_delta(io0, io_counters(), added, "add_per_row")
        add_io["add_row_s"] = add_s / added
        add_io.update({f"add_row_{k}": v / added for k, v in add_spent.items()})
        params, fit_s = self.fit()
        return {
            "n": float(n),
            "add_cum_s": self.add_cum_s,
            "add_amort_s": self.add_cum_s / n,
            "add_metric_cum_s": self.metric_cum_s,
            "add_store_amort_s": (self.add_cum_s - self.metric_cum_s) / n,
            "create_s": self.create_s,
            "prime_s": self.prime_s,
            "add_s": add_s,
            "fit_s": fit_s,
            **add_io,
            **self.query(params),
            "mem_mib": cgroup_mib("memory.current"),
            "mem_anon_mib": cgroup_stat_mib("anon"),
            "mem_file_mib": cgroup_stat_mib("file"),
            "mem_peak_mib": cgroup_mib("memory.peak"),
        }


def shape_fits(
    rows_so_far: list[dict[str, float]], shapes: dict[str, tuple[str, ...]]
) -> dict[str, ShapeFit]:
    ns = [r["n"] for r in rows_so_far]
    return {m: shape_fit(ns, [r[m] for r in rows_so_far], t) for m, t in shapes.items()}


def shape_errors(rows_so_far: list[dict[str, float]]) -> dict[str, float]:
    out = {
        f"{m}_lnN_err": f.rms_log
        for m, f in shape_fits(rows_so_far, LNN_SHAPES).items()
    }
    lin = shape_fits(rows_so_far, LINEAR_SHAPES)
    out.update({f"{m}_lin_err": f.rms_log for m, f in lin.items()})
    return out


def shape_label(terms: tuple[str, ...]) -> str:
    return " + ".join(
        ["b0", *(f"b{i + 1}*{TERM_LABELS[t]}" for i, t in enumerate(terms))]
    )


def format_row(pattern: str, row: dict[str, float]) -> str:
    vals = " ".join(
        format_directed("LARGER" if k in LARGER_METRICS else "SMALLER", k, f"{v:.6g}")
        for k, v in row.items()
        if k != "n"
    )
    return f"EVAL: {format_plain('pattern', pattern)} {format_plain('n', int(row['n']))} {vals}"


def format_shape(metric: str, fit: ShapeFit, alt: ShapeFit) -> str:
    coefs = ",".join(f"{c:.4g}" for c in fit.coefs)
    return "SHAPE: " + " ".join(
        [
            format_plain("metric", metric),
            format_plain("lnN_shape", f"'{shape_label(fit.terms)}'"),
            format_plain("coefs", coefs),
            format_directed("SMALLER", "lnN_rms_log_err", f"{fit.rms_log:.4g}"),
            format_plain("linear_shape", f"'{shape_label(alt.terms)}'"),
            format_plain("linear_rms_log_err", f"{alt.rms_log:.4g}"),
        ]
    )


def format_residuals(fits: dict[str, ShapeFit]) -> list[str]:
    first = next(iter(fits.values()))
    lines = []
    for i, n in enumerate(first.ns):
        vals = " ".join(
            format_plain(f"{m}_lnN_log_resid", f"{f.log_resid[i]:+.4f}")
            for m, f in fits.items()
            if len(f.log_resid) > i
        )
        lines.append(f"RESID: {format_plain('n', int(n))} {vals}")
    return lines


def header(config: LnNConfig, work_dir: str) -> str:
    limits = " ".join(format_plain(k, v) for k, v in cgroup_limits().items())
    grid = ",".join(map(str, config.n_grid))
    cfg = " ".join(format_plain(k, v) for k, v in asdict(config).items())
    return (
        f"lnn_scaling: model = {config.model_name} kind = {config.workload.kind} {cfg} "
        f"n_grid = {grid} work_fs = {fs_type(work_dir)} {limits}"
    )


def decade_ratios(rows_done: list[dict[str, float]]) -> list[dict[str, float]]:
    by_n = {int(r["n"]): r for r in rows_done}
    out = []
    for n, row in by_n.items():
        prev = by_n.get(n // 10) if n % 10 == 0 else None
        if prev is None or n < 100:
            continue
        ratios = {"n": float(n), "lnN_ratio": float(np.log(n) / np.log(n // 10))}
        for m in DECADE_METRICS:
            a, b = row.get(m, float("nan")), prev.get(m, float("nan"))
            ratios[m] = a / b if b > 0 else float("nan")
        out.append(ratios)
    return out


def _decade_field(key: str, value: float) -> str:
    if key == "n":
        return format_plain("n", int(value))
    label = key if key == "lnN_ratio" else f"{key}_ratio"
    return format_plain(label, f"{value:.3g}")


def format_decades(rows_done: list[dict[str, float]]) -> list[str]:
    return [
        "DECADE: " + " ".join(_decade_field(k, v) for k, v in r.items())
        for r in decade_ratios(rows_done)
    ]


def summarize(rows_done: list[dict[str, float]]) -> list[str]:
    fits = shape_fits(rows_done, LNN_SHAPES)
    alts = shape_fits(rows_done, LINEAR_SHAPES)
    lines = [format_shape(m, fits[m], alts[m]) for m in fits]
    return lines + format_residuals(fits) + format_decades(rows_done)


def _write_row(out: TextIO | None, pattern: str, row: dict[str, float]) -> None:
    if out is not None:
        out.write(json.dumps({"pattern": pattern, **row}) + "\n")
        out.flush()


def _run_checkpoints(
    config: LnNConfig, out: TextIO | None, parent: str | None
) -> list[dict[str, float]]:
    done: list[dict[str, float]] = []
    with scoped_work_dir(WORK_DIR_PREFIX, work_parent(parent)) as work_dir:
        print(header(config, work_dir), flush=True)
        run = LnNRun(config, work_dir)
        for n in config.n_grid:
            row = run.checkpoint(n)
            done.append(row)
            row.update(shape_errors(done))
            print(format_row(config.pattern, row), flush=True)
            _write_row(out, config.pattern, row)
    return done


def run_lnn_scaling(
    config: LnNConfig, out_path: str | None = None, parent: str | None = None
) -> list[dict[str, float]]:
    with contextlib.ExitStack() as stack:
        out = (
            stack.enter_context(open(out_path, "w", encoding="utf-8"))
            if out_path
            else None
        )
        done = _run_checkpoints(config, out, parent)
    for line in summarize(done):
        print(line, flush=True)
    return done
