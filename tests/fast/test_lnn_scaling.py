from __future__ import annotations

import json
import math
import subprocess

import numpy as np
import pytest
from click.testing import CliRunner

from evals.harness import lnn_scaling as mod
from evals.harness.scaling_fit import shape_fit
from ops import cgroup
from ops import lnn_scaling as cli

NS = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
TINY = {
    "max_n": 30,
    "num_test": 20,
    "num_draws": 2,
    "k": 3,
    "num_fit_candidates": 3,
    "num_fit_samples": 3,
}


def test_shape_fit_is_exact_for_lnn_and_n_lnn() -> None:
    per_op = shape_fit(NS, [2 + 0.5 * math.log(n) for n in NS], ("lnN",))
    assert per_op.rms_log < 1e-9
    assert per_op.coefs == pytest.approx((2.0, 0.5))
    cum = shape_fit(NS, [n * (1 + math.log(n)) for n in NS], ("N", "NlnN"))
    assert cum.rms_log < 1e-9
    assert len(cum.log_resid) == len(NS)


def test_shape_error_is_unbounded_for_large_departures() -> None:
    ys = [1 + 0.1 * math.log(n) for n in NS[:-1]] + [1000.0]
    fit = shape_fit(NS, ys, ("lnN",))
    assert fit.log_resid[-1] > math.log(10)
    assert fit.rms_log > 1.0


def test_shape_fit_flags_non_lnn_growth_and_decrease() -> None:
    assert shape_fit(NS, [1e-3 + n**0.5 for n in NS], ("lnN",)).rms_log > 0.3
    assert shape_fit(NS, [5 - 0.5 * math.log(n) for n in NS], ("lnN",)).rms_log > 0.3
    linear = [1 + n for n in NS]
    assert shape_fit(NS, linear, ("N",)).rms_log < 1e-9
    assert shape_fit(NS, linear, ("lnN",)).rms_log > 0.3


def test_shape_fit_needs_more_points_than_coefficients() -> None:
    fit = shape_fit([1, 3, 10], [1.0, math.nan, 0.0], ("lnN",))
    assert fit.ns == (1.0,)
    assert math.isnan(fit.rms_log)
    assert all(math.isnan(c) for c in fit.coefs)


def test_config_grid_and_validation() -> None:
    assert mod.N_GRID[0] == 1 and mod.N_GRID[-1] == 1_000_000_000
    assert mod.LnNConfig().n_grid[-1] == 1_000_000
    assert mod.LnNConfig(max_n=100).n_grid == (1, 3, 10, 30, 100)
    assert mod.LnNConfig(pattern="optimizer").workload.kind == "trajectory"
    with pytest.raises(ValueError, match="pattern"):
        mod.LnNConfig(pattern="bogus")
    with pytest.raises(ValueError, match=">= 1"):
        mod.LnNConfig(num_draws=0)


def test_shape_label_and_errors() -> None:
    assert mod.shape_label(("N", "NlnN")) == "b0 + b1*N + b2*N*lnN"
    rows = [
        {"n": float(n), "add_cum_s": n * (1 + math.log(n)), "post_s": 1 + math.log(n)}
        for n in NS
    ]
    for row in rows:
        row["draw_s"] = row["post_s"]
    errs = mod.shape_errors(rows)
    assert errs["post_s_lnN_err"] < 1e-9
    assert errs["add_cum_s_lnN_err"] < 1e-9
    assert errs["post_s_lin_err"] > 0.1
    decades = mod.decade_ratios(rows)
    assert [int(d["n"]) for d in decades] == [100, 300, 1000, 3000, 10000]
    lines = mod.summarize(rows)
    assert len(lines) == len(mod.LNN_SHAPES) + len(NS) + len(decades)
    assert sum(line.startswith("DECADE:") for line in lines) == len(decades)


def test_decade_ratio_is_ln_ratio_for_ln_cost_and_ten_for_linear() -> None:
    rows = [{"n": float(n), "post_s": math.log(n), "add_row_s": float(n)} for n in NS]
    for d in mod.decade_ratios(rows):
        assert d["post_s"] == pytest.approx(d["lnN_ratio"])
        assert d["add_row_s"] == pytest.approx(10.0)
        assert math.isnan(d["draw_s"])


def test_config_rejects_invalid_store_combinations() -> None:
    with pytest.raises(ValueError, match="O1F"):
        mod.LnNConfig(o1_kind="graph")
    with pytest.raises(ValueError, match="O1F"):
        mod.LnNConfig(store="O1", o1_kind="graph")
    with pytest.raises(ValueError, match="OLOGN"):
        mod.LnNConfig(store="O1F", weighting=False)
    cfg = mod.LnNConfig(store="O1F", o1_kind="graph")
    assert cfg.model_name == "O1F_graph"
    assert mod.LnNConfig().model_name == mod.MODEL
    assert mod.LnNConfig(weighting=False).model_name == "bpann_disk"


def test_scope_command_wraps_with_limits_and_env() -> None:
    cmd = cgroup.scope_command(["python", "x.py"], env={"A": "1"})
    assert cmd[:4] == ["systemd-run", "--user", "--scope", "--quiet"]
    assert f"--property=MemoryMax={cgroup.EVAL_MEMORY_BYTES}" in cmd
    assert "--property=MemorySwapMax=0" in cmd
    assert cmd[-4:] == ["env", "A=1", "python", "x.py"]
    assert cgroup.scope_command(["p"])[-2:] == ["--", "p"]


def test_cgroup_files_are_parsed(tmp_path) -> None:
    assert cgroup.own_cgroup_dir("0::/a/b.scope\n") == cgroup.CGROUP_ROOT / "a/b.scope"
    assert cgroup.own_cgroup_dir("1:cpu:/x\n") is None
    (tmp_path / "memory.peak").write_text("2097152\n")
    (tmp_path / "memory.max").write_text("max\n")
    (tmp_path / "memory.stat").write_text("anon 1048576\nfile 3145728\n")
    assert cgroup.cgroup_mib("memory.peak", tmp_path) == 2.0
    assert math.isnan(cgroup.cgroup_mib("memory.max", tmp_path))
    assert cgroup.cgroup_stat_mib("anon", tmp_path) == 1.0
    assert cgroup.cgroup_stat_mib("file", tmp_path) == 3.0
    assert math.isnan(cgroup.cgroup_stat_mib("missing", tmp_path))
    limits = cgroup.cgroup_limits(tmp_path)
    assert limits["memory.max"] == "max" and limits["cpu.max"] == "unknown"


def test_inner_argv_disables_rescoping() -> None:
    options = {"num_obs": 30, "num_dim": 4, "num_test": 5, "out": None}
    argv = cli.inner_argv("optimizer", options)
    assert argv[2:4] == ["optimizer", "--no-cgroup"]
    assert argv[4:] == ["--num_obs", "30", "--num_dim", "4", "--num-test", "5"]


def test_cli_scoped_launch_reports_failure(monkeypatch) -> None:
    seen: list[list[str]] = []

    def fake_run(command, check):
        seen.append(command)
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = CliRunner().invoke(cli.main, ["optimizer", "--num_obs", "3"])
    assert result.exit_code != 0
    assert "status 3" in result.output
    assert seen[0][0] == "systemd-run" and "--no-cgroup" in seen[0]
    tail = seen[0][seen[0].index("optimizer") :]
    assert tail[:4] == ["optimizer", "--no-cgroup", "--num_obs", "3"]
    assert tail[4:6] == ["--num_dim", "10"]


@pytest.mark.parametrize("pattern", ["uniform", "optimizer"])
def test_tiny_run_reports_every_checkpoint(tmp_path, pattern: str) -> None:
    out = tmp_path / "rows.jsonl"
    rows = mod.run_lnn_scaling(
        mod.LnNConfig(pattern=pattern, **TINY), out_path=str(out), parent=str(tmp_path)
    )
    assert [r["n"] for r in rows] == [1.0, 3.0, 10.0, 30.0]
    assert np.diff([r["add_cum_s"] for r in rows]).min() >= 0
    for key in ("post_s", "draw_s", "nrmse", "loglik", "post_s_lnN_err"):
        assert key in rows[-1]
    assert math.isfinite(rows[-1]["post_s_lnN_err"])
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["pattern"] for line in lines] == [pattern] * 4


@pytest.mark.parametrize("pattern", ["uniform", "optimizer"])
def test_cli_command_runs_its_pattern_in_process(tmp_path, pattern: str) -> None:
    args = [pattern, "--no-cgroup", "--num_obs", "1e1", "--num_dim", "3"]
    args += ["--num-test", "10", "--num-draws", "1", "--work-parent", str(tmp_path)]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0, result.output
    assert result.output.count(f"EVAL: pattern = {pattern}") == 3
    assert "SHAPE: metric = post_s" in result.output


def test_cli_defaults_are_ten_dims_and_a_million_obs(monkeypatch) -> None:
    seen: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        cli, "run_here", lambda pattern, options: seen.append((pattern, options))
    )
    for argv in (
        ["uniform", "--no-cgroup"],
        ["optimizer", "--no-cgroup", "--num-obs", "3e2"],
    ):
        result = CliRunner().invoke(cli.main, argv)
        assert result.exit_code == 0, result.output
    assert [p for p, _ in seen] == ["uniform", "optimizer"]
    assert seen[0][1]["num_obs"] == 10**6 and seen[0][1]["num_dim"] == 10
    assert seen[1][1]["num_obs"] == 300


@pytest.mark.parametrize("value", ["0", "2.5", "lots"])
def test_cli_rejects_bad_num_obs(value: str) -> None:
    result = CliRunner().invoke(
        cli.main, ["uniform", "--no-cgroup", "--num_obs", value]
    )
    assert result.exit_code == 2
    assert "--num_obs" in result.output or "num_obs" in result.output


def test_cli_has_only_the_two_commands_and_no_pattern_option() -> None:
    assert sorted(cli.main.commands) == ["optimizer", "uniform"]
    result = CliRunner().invoke(cli.main, ["uniform", "--pattern", "optimizer"])
    assert result.exit_code == 2


def test_run_lnn_scaling_graph_store_reports_io_and_restores_env(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv(mod.O1_KIND_ENV, "lsm")
    cfg = mod.LnNConfig(store="O1F", o1_kind="graph", **TINY)
    rows = mod.run_lnn_scaling(cfg, parent=str(tmp_path))
    assert [r["n"] for r in rows] == [1.0, 3.0, 10.0, 30.0]
    for key in (
        "add_row_s",
        "add_per_row_write_bytes",
        "post_per_point_read_bytes",
        "draw_per_point_read_bytes",
        "query_per_point_read_bytes",
    ):
        assert math.isfinite(rows[-1][key])
    assert mod.os.environ[mod.O1_KIND_ENV] == "lsm"


def test_run_lnn_scaling_o1_and_o1f_default_stores(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(mod.O1_KIND_ENV, "graph")
    for store in ("O1", "O1F", "LNN"):
        cfg = mod.LnNConfig(store=store, **TINY)
        rows = mod.run_lnn_scaling(cfg, parent=str(tmp_path))
        assert [r["n"] for r in rows] == [1.0, 3.0, 10.0, 30.0]
        assert math.isfinite(rows[-1]["post_s"])
        assert math.isfinite(rows[-1]["draw_s"])
    assert mod.os.environ[mod.O1_KIND_ENV] == "graph"


def test_lnn_store_reopens_with_same_store_type(tmp_path) -> None:
    from enn.enn.enn_class import EpistemicNearestNeighbors
    from enn.enn.enn_store import ENNStore

    rng = np.random.default_rng(7)
    x = rng.random((200, 4))
    y = (np.sin(2 * np.pi * x[:, :1])).reshape(-1, 1)
    model_dir = tmp_path / "lnn_reopen"
    model_dir.mkdir()
    model = EpistemicNearestNeighbors(x, y, work_dir=model_dir, store=ENNStore.LNN)
    model.persist_index_to_disk()
    del model
    reopened = EpistemicNearestNeighbors.open(model_dir)
    assert reopened.store == ENNStore.LNN
    assert len(reopened) == 200
