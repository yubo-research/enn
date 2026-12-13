from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from enn.enn.enn_class import EpistemicNearestNeighbors
from enn.enn.enn_fitter import ENNStatefulFitter
from enn.turbo.config.enn_x_scaling import ENNMetricLearning
from evals.harness.metric_12d_results import (
    CheckpointResult,
    CheckpointSummary,
    format_eval_line,
    format_seed_line,
    summarize,
)
from evals.harness.metrics import predictive_loglik, rmse
from evals.harness.work_dirs import scoped_work_dir
from ops.stress import DRAW_FLAGS

NUM_DIM = 12
NOISE_STD = 0.1
N_GRID: tuple[int, ...] = (
    10,
    30,
    100,
    300,
    1000,
    3000,
    10000,
    30000,
    100000,
    300000,
    1000000,
)
NUM_TEST = 1000
BATCH = 500
K = 10
NUM_FIT_CANDIDATES = 100
NUM_FIT_SAMPLES = 100
SEED = 0
NUM_SEEDS = 10
MODELS: tuple[str, ...] = (
    "bpann_disk",
    "bpann_disk_auto",
)
BPANN_METRIC_LEARNING: dict[str, ENNMetricLearning] = {
    "bpann_disk": ENNMetricLearning.NONE,
    "bpann_disk_auto": ENNMetricLearning.AUTO,
}
WORK_DIR_PREFIX = "enn_metric_12d_"
WORK_DIR_PARENT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Metric12dConfig:
    n_grid: tuple[int, ...] = N_GRID
    num_test: int = NUM_TEST
    batch: int = BATCH
    k: int = K
    num_fit_candidates: int = NUM_FIT_CANDIDATES
    num_fit_samples: int = NUM_FIT_SAMPLES
    seed: int = SEED
    num_seeds: int = NUM_SEEDS
    num_rows: int | None = None

    def stream_rows(self) -> int:
        return max(self.n_grid) if self.num_rows is None else self.num_rows


DataFn = Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]


def make_data(num_obs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    x = rng.random((num_obs, NUM_DIM))
    f = np.sin(6 * np.pi * x[:, 0]) + np.sin(6 * np.pi * x[:, 1])
    y = f + NOISE_STD * rng.standard_normal(num_obs)
    return x, y.reshape(-1, 1)


def build_model(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    work_dir: str,
    families: object = None,
) -> EpistemicNearestNeighbors:
    if name not in BPANN_METRIC_LEARNING:
        raise ValueError(f"unknown model {name!r}")
    model_dir = os.path.join(work_dir, name)
    os.makedirs(model_dir, exist_ok=True)
    return EpistemicNearestNeighbors(
        x,
        y,
        weighting=name == "bpann_disk_auto",
        work_dir=model_dir,
        families=families,
    )


class StreamedModel:
    def __init__(
        self,
        name: str,
        work_dir: str,
        config: Metric12dConfig,
        families: object = None,
    ) -> None:
        self.name = name
        self.families = families
        self.work_dir = work_dir
        self.config = config
        self.model: EpistemicNearestNeighbors | None = None
        self.params: object = None
        self.fitter = ENNStatefulFitter(
            k=config.k,
            seed=int(np.random.default_rng(config.seed + 1).integers(2**63 - 1)),
        )

    def _add_rows(self, x: np.ndarray, y: np.ndarray) -> None:
        if self.model is None:
            self.model = build_model(
                self.name, x[:0], y[:0], self.work_dir, self.families
            )
        self.model.add(x, y)
        self.model.ensure_index_sync()

    def advance(self, count: int, data: DataFn, rng: np.random.Generator) -> float:
        t0 = time.perf_counter()
        for start in range(0, count, self.config.batch):
            self._add_rows(*data(min(count - start, self.config.batch), rng))
        assert self.model is not None
        self.params = self.fitter.ask(
            self.model,
            num_fit_candidates=self.config.num_fit_candidates,
            num_fit_samples=self.config.num_fit_samples,
        )
        return time.perf_counter() - t0

    def query(self, x_test: np.ndarray):
        assert self.model is not None
        t0 = time.perf_counter()
        post = self.model.posterior(x_test, params=self.params, flags=DRAW_FLAGS)
        return post, time.perf_counter() - t0


def run_model(
    name: str,
    work_dir: str,
    config: Metric12dConfig,
    data: DataFn = make_data,
    families: object = None,
) -> list[CheckpointResult]:
    train_rng, test_rng = np.random.default_rng(config.seed).spawn(2)
    x_test, y_test = data(config.num_test, test_rng)
    y_test_std = float(np.std(y_test))
    streamed = StreamedModel(name, work_dir, config, families)
    results: list[CheckpointResult] = []
    lo = 0
    for hi in config.n_grid:
        add_s = streamed.advance(hi - lo, data, train_rng)
        post, query_s = streamed.query(x_test)
        result = CheckpointResult(
            model=name,
            num_obs=hi,
            loglik=predictive_loglik(post, y_test),
            nrmse=rmse(y_test, post.mean()) / y_test_std,
            add_s=add_s,
            query_s=query_s,
        )
        print(format_seed_line(config.seed, result), flush=True)
        results.append(result)
        lo = hi
    return results


def data_dim(data: DataFn) -> int:
    x, _ = data(1, np.random.default_rng(0))
    return int(x.shape[1])


def run_eval(
    config: Metric12dConfig | None = None,
    models: tuple[str, ...] = MODELS,
    data: DataFn = make_data,
    *,
    problem: str | None = None,
    families: object = None,
) -> list[CheckpointSummary]:
    cfg = Metric12dConfig() if config is None else config
    if list(cfg.n_grid) != sorted(set(cfg.n_grid)) or cfg.n_grid[0] < 1:
        raise ValueError("n_grid must be strictly increasing and start at >= 1")
    if cfg.num_seeds < 1:
        raise ValueError("num_seeds must be >= 1")
    if cfg.stream_rows() < max(cfg.n_grid):
        raise ValueError("num_rows must be >= max(n_grid)")
    print(
        f"num_dim={data_dim(data)} num_test={cfg.num_test} batch={cfg.batch} k={cfg.k} "
        f"seed={cfg.seed} num_seeds={cfg.num_seeds} models={','.join(models)}",
        flush=True,
    )
    results: list[CheckpointResult] = []
    for i in range(cfg.num_seeds):
        seed_cfg = replace(cfg, seed=cfg.seed + i)
        with scoped_work_dir(WORK_DIR_PREFIX, parent=WORK_DIR_PARENT) as work_dir:
            for name in models:
                results.extend(run_model(name, work_dir, seed_cfg, data, families))
    summaries = summarize(results)
    for summary in summaries:
        line = format_eval_line(summary)
        if problem is not None:
            line = line.replace("EVAL: ", f"EVAL: problem = {problem} ", 1)
        print(line, flush=True)
    return summaries
