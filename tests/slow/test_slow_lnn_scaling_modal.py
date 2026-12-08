from __future__ import annotations

import json

import pytest

from ops import lnn_scaling_modal as runs


def one_busy_cpu(cwd, expected):
    measured = [{"workers": 2, "cpus_in_use": 1.0, "iterations_per_s": 5e7}]
    return {
        "expected_cpus": expected,
        "quota_cpus": 1.0,
        "measured": measured,
        "violations": [],
    }


@pytest.mark.slow
def test_remote_body_runs_the_real_experiment_process(tmp_path, monkeypatch) -> None:
    """End to end: run_experiment launches ops/lnn_scaling.py and keeps its output."""
    monkeypatch.setenv("ENN_EVAL_WORK_PARENT", str(tmp_path / "work"))
    monkeypatch.setattr(runs, "check_cpu_limit", one_busy_cpu)
    experiment = runs.Experiment("optimizer", 3, 0)
    options = {"num_obs": 3, "num_test": 5, "num_draws": 1}
    status = runs.run_experiment(
        "RUN1", experiment, options, tmp_path / "vol", lambda: None
    )
    exp_dir = tmp_path / "vol" / "RUN1" / experiment.name
    log = (exp_dir / runs.LOG).read_text()
    assert status["state"] == "ok" and status["rc"] == 0, log
    rows = [json.loads(line) for line in (exp_dir / runs.ROWS).read_text().splitlines()]
    assert [row["n"] for row in rows] == [1.0, 3.0]
    assert all(row["post_s"] > 0 for row in rows)
    assert "pattern = optimizer" in log and "num_dim = 3" in log
    assert 0 < status["peak_charged_mib"] <= status["peak_rss_mib"]
