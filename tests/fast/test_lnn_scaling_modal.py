from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from ops import lnn_scaling as cli
from ops import lnn_scaling_modal as runs
from ops import modal_runtime

MIB = 2**20


def test_submit_runs_every_pattern_dim_and_seed_once_without_local_options(
    monkeypatch,
) -> None:
    seen: list[tuple] = []

    def fake_submit(experiments, options, echo):
        seen.append((experiments, options))
        echo("fake submit")
        return "RUN1"

    monkeypatch.setattr(runs, "submit", fake_submit)
    argv = ["submit", "uniform", "optimizer", "uniform", "--num-obs", "1e3"]
    argv += ["--num-dim", "3", "--num-dim", "30", "--seed", "1"]
    result = CliRunner().invoke(cli.main, argv)
    assert result.exit_code == 0, result.output
    assert "fake submit" in result.output and "RUN_ID RUN1" in result.output
    experiments, options = seen[0]
    assert [e.name for e in experiments] == [
        "uniform-d3-s1",
        "uniform-d30-s1",
        "optimizer-d3-s1",
        "optimizer-d30-s1",
    ]
    assert options["num_obs"] == 1000
    assert not {"cgroup", "work_parent", "out", "num_dim", "seed"} & set(options)


def test_submit_defaults_to_one_dim_and_seed(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(runs, "submit", lambda e, o, echo: seen.append(e) or "R")
    assert CliRunner().invoke(cli.main, ["submit", "uniform"]).exit_code == 0
    assert [e.name for e in seen[0]] == ["uniform-d10-s0"]


def test_experiment_options_add_its_dim_and_seed() -> None:
    experiment = runs.Experiment("optimizer", 3, 7)
    assert experiment.options({"num_obs": 10, "seed": 0}) == {
        "num_obs": 10,
        "num_dim": 3,
        "seed": 7,
    }


def cpu_check(cpus_in_use: float, violations: list[str]):
    def check(cwd, expected):
        return {
            "expected_cpus": expected,
            "quota_cpus": 1.0,
            "measured": [
                {"workers": 2, "cpus_in_use": cpus_in_use, "iterations_per_s": 5e7}
            ],
            "violations": violations,
        }

    return check


PASSING_CHECK = cpu_check(1.01, [])


# Stands in for the experiment process: echoes the options it was given and
# writes two rows to --out. The real child spends ~0.5 s of CPU importing
# numpy/scipy/enn, which under a loaded `kiss test` pushed these tests past their
# 3 s budget; tests/slow/test_slow_lnn_scaling_modal.py runs the real one.
STAND_IN_CHILD = """
import json, sys, time
args = sys.argv[1:]
print("pattern =", args[1], flush=True)
flags = dict(zip(args[3::2], args[4::2]))
for flag, value in flags.items():
    print(flag.lstrip("-"), "=", value, flush=True)
with open(flags["--out"], "w") as out:
    out.writelines(json.dumps({"n": n}) + "\\n" for n in (1.0, 3.0))
time.sleep(0.3)
"""


REAL_INNER_ARGV = cli.inner_argv


def stand_in_argv(pattern: str, options: dict[str, object]) -> list[str]:
    real = REAL_INNER_ARGV(pattern, options)
    return [sys.executable, "-c", STAND_IN_CHILD, *real[2:]]


def tiny_experiment(
    tmp_path, monkeypatch, check=PASSING_CHECK
) -> tuple[runs.Status, list[str]]:
    monkeypatch.setenv("ENN_EVAL_WORK_PARENT", str(tmp_path / "work"))
    monkeypatch.setattr(runs, "check_cpu_limit", check)
    monkeypatch.setattr(cli, "inner_argv", stand_in_argv)
    commits: list[str] = []
    options = {"num_obs": 3, "num_test": 5, "num_draws": 1}
    status = runs.run_experiment(
        "RUN1",
        runs.Experiment("optimizer", 3, 0),
        options,
        tmp_path / "vol",
        lambda: commits.append("commit"),
    )
    return status, commits


def test_remote_body_writes_status_rows_and_log_to_its_own_directory(
    tmp_path, monkeypatch, capsys
) -> None:
    status, commits = tiny_experiment(tmp_path, monkeypatch)
    exp_dir = tmp_path / "vol" / "RUN1" / "optimizer-d3-s0"
    assert status["state"] == "ok" and status["rc"] == 0
    assert json.loads((exp_dir / runs.STATUS).read_text())["state"] == "ok"
    rows = [json.loads(line) for line in (exp_dir / runs.ROWS).read_text().splitlines()]
    assert [row["n"] for row in rows] == [1.0, 3.0]
    log = (exp_dir / runs.LOG).read_text()
    assert "pattern = optimizer" in log and "num_dim = 3" in log
    assert capsys.readouterr().out == log
    assert len(commits) >= 3
    assert 0 < status["peak_charged_mib"] <= status["peak_rss_mib"]


def test_machine_spec_is_saved_and_logged_before_the_experiment(
    tmp_path, monkeypatch
) -> None:
    status, _ = tiny_experiment(tmp_path, monkeypatch)
    exp_dir = tmp_path / "vol" / "RUN1" / "optimizer-d3-s0"
    spec = json.loads((exp_dir / runs.MACHINE).read_text())
    assert spec["cpu_check"]["measured"][0]["cpus_in_use"] == 1.01
    assert spec["cpu_count"] >= 1 and spec["cpuinfo"]["processors"] >= 1
    log = (exp_dir / runs.LOG).read_text()
    assert log.index("cpu check: 2 busy worker(s) -> 1.01 CPUs") < log.index(
        "pattern ="
    )
    assert status["cpus_in_use"] == 1.01 and status["cpu_violations"] == []
    assert status["cpu_limit"] == 1


def test_experiment_does_not_run_when_the_cpu_limit_fails(
    tmp_path, monkeypatch
) -> None:
    problem = "2 busy workers ran on 2.00 CPUs at once, expected at most 1"
    status, commits = tiny_experiment(tmp_path, monkeypatch, cpu_check(2.0, [problem]))
    exp_dir = tmp_path / "vol" / "RUN1" / "optimizer-d3-s0"
    assert status["state"] == "cpu_limit" and "rc" not in status
    assert not (exp_dir / runs.ROWS).exists()
    assert json.loads((exp_dir / runs.STATUS).read_text())["cpu_violations"] == [
        problem
    ]
    assert f"CPU LIMIT VIOLATION: {problem}" in (exp_dir / runs.LOG).read_text()
    assert len(commits) >= 3


def python_process(code: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code])


def test_memory_watch_kills_a_process_over_its_cap() -> None:
    code = "import time; b = bytearray(64 * 2**20); b[::4096] = b'x' * len(b[::4096]); time.sleep(20)"
    proc = python_process(code)
    with runs.MemoryWatch(proc, 16 * MIB) as watch:
        rc = proc.wait(timeout=10)
    assert watch.exceeded and rc < 0
    assert runs.final_state(rc, watch.exceeded) == "memory_cap"
    assert watch.peak_mib()["peak_charged_mib"] > 16


def test_memory_watch_leaves_a_process_under_its_cap() -> None:
    proc = python_process("import time; time.sleep(0.6)")
    with runs.MemoryWatch(proc, 512 * MIB) as watch:
        rc = proc.wait(timeout=10)
    assert rc == 0 and not watch.exceeded
    assert runs.final_state(rc, watch.exceeded) == "ok"
    assert runs.final_state(3, False) == "failed"


def test_charged_memory_leaves_out_shared_libraries() -> None:
    smaps = "00400000-00500000 r-xp 00000000 08:01 12 /usr/bin/python3.13\nRss:                 100 kB\n7f00-7f10 r-xp 00000000 08:01 13 /usr/lib/libopenblas.so.0\nRss:                1000 kB\n7f10-7f20 rw-p 00000000 00:00 0 \nSize:                 8 kB\nRss:                  10 kB\n7f20-7f30 r--p 00000000 08:01 14 /x/enn_rust.cpython-313-x86_64-linux-gnu.so\nRss:                 500 kB\n7f30-7f40 rw-s 00000000 08:01 15 /root/.cache/enn_evals/store/run.dat\nRss:                  40 kB"
    assert runs.charged_rss(smaps) == (150 * 1024, 1650 * 1024)
    assert runs.process_rss_bytes(2**22 + 12345) == (0, 0)


def test_committer_commits_at_most_once_per_interval() -> None:
    commits: list[int] = []
    committer = runs.Committer(lambda: commits.append(1), interval=3600)
    committer.maybe()
    committer.now()
    committer.maybe()
    assert commits == [1]
    eager = runs.Committer(lambda: commits.append(2), interval=0)
    eager.maybe()
    assert commits == [1, 2]


def fake_volume(files: dict[str, bytes]) -> runs.ReadFile:
    return files.get


def manifest(*names: str) -> bytes:
    experiments = [runs.Experiment(name, 3, 0) for name in names]
    ids = [f"fc-{name}" for name in names]
    return json.dumps(runs.build_manifest("R", experiments, {}, ids)).encode()


def status_bytes(**fields) -> bytes:
    return json.dumps(fields).encode()


def test_snapshots_report_each_experiment_without_waiting_for_the_others() -> None:
    files = {
        "R/manifest.json": manifest("uniform", "optimizer"),
        "R/uniform-d3-s0/status.json": status_bytes(
            state="ok", peak_charged_mib=45.0, cpus_in_use=1.02
        ),
        "R/uniform-d3-s0/rows.jsonl": b'{"n": 1}\n{"n": 1000000}\n',
        "R/uniform-d3-s0/log.txt": b"done\n",
    }
    checked: list[str] = []

    def check_call(call_id):
        checked.append(call_id)

    snaps = runs.run_snapshots(fake_volume(files), "R", check_call)
    assert snaps["uniform-d3-s0"].status["state"] == "ok"
    assert snaps["uniform-d3-s0"].status["rows"] == 2
    assert snaps["optimizer-d3-s0"].status["state"] == "submitted"
    assert set(snaps["optimizer-d3-s0"].files) == {runs.STATUS}
    assert checked == ["fc-optimizer"]
    table = runs.format_status(snaps)
    assert "uniform-d3-s0    ok" in table and "1000000" in table and "45" in table
    assert table.splitlines()[0].endswith("cpus") and "1.02" in table


def test_a_crashed_call_overrides_a_running_status() -> None:
    files = {
        "R/manifest.json": manifest("uniform"),
        "R/uniform-d3-s0/status.json": status_bytes(state="running"),
        "R/uniform-d3-s0/rows.jsonl": b'{"n": 3}\n',
    }
    crash = {"state": "crashed", "error": "InternalFailure: exit code 137"}
    snaps = runs.run_snapshots(fake_volume(files), "R", lambda _id: crash)
    status = snaps["uniform-d3-s0"].status
    assert status["state"] == "crashed" and status["last_n"] == 3
    saved = json.loads(snaps["uniform-d3-s0"].files[runs.STATUS])
    assert saved["error"].startswith("InternalFailure")


def test_a_half_written_row_is_left_out_until_it_is_complete() -> None:
    files = {
        "R/manifest.json": manifest("uniform"),
        "R/uniform-d3-s0/status.json": status_bytes(state="running"),
        "R/uniform-d3-s0/rows.jsonl": b'{"n": 1}\n{"n": 3}\n\x00\x00{"n',
    }
    snap = runs.run_snapshots(fake_volume(files), "R", lambda _id: None)[
        "uniform-d3-s0"
    ]
    assert snap.status["rows"] == 2 and snap.status["last_n"] == 3
    assert snap.files[runs.ROWS] == b'{"n": 1}\n{"n": 3}\n'
    assert runs.complete_lines(None) is None and runs.complete_lines(b"{") == b""


def test_status_file_is_replaced_atomically(tmp_path) -> None:
    path = tmp_path / runs.STATUS
    runs.write_json(path, {"state": "running"})
    runs.write_json(path, {"state": "ok"})
    assert json.loads(path.read_text()) == {"state": "ok"}
    assert [p.name for p in tmp_path.iterdir()] == [runs.STATUS]


def test_unknown_run_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="no run"):
        runs.run_snapshots(fake_volume({}), "nope", lambda _id: None)


def patch_volume(monkeypatch, files: dict[str, bytes]) -> None:
    monkeypatch.setattr(runs, "results_volume", lambda: "volume")
    monkeypatch.setattr(runs, "volume_reader", lambda volume: fake_volume(files))
    monkeypatch.setattr(runs, "call_state", lambda _id: None)
    monkeypatch.setattr(
        runs, "list_runs", lambda volume: sorted({p.split("/")[0] for p in files})
    )


def test_fetch_saves_the_files_that_exist_so_far(tmp_path, monkeypatch) -> None:
    files = {
        "R/manifest.json": manifest("uniform", "optimizer"),
        "R/uniform-d3-s0/status.json": status_bytes(state="running"),
        "R/uniform-d3-s0/rows.jsonl": b'{"n": 1}\n',
        "R/uniform-d3-s0/machine.json": b'{"cpu_count": 2}\n',
    }
    patch_volume(monkeypatch, files)
    result = CliRunner().invoke(cli.main, ["fetch", "R", "--dest", str(tmp_path)])
    assert result.exit_code == 0, result.output
    exp_dir = tmp_path / "R" / "uniform-d3-s0"
    assert (exp_dir / runs.ROWS).read_bytes() == b'{"n": 1}\n'
    assert json.loads((exp_dir / runs.STATUS).read_text())["rows"] == 1
    assert (tmp_path / "R" / "optimizer-d3-s0" / runs.STATUS).exists()
    assert (exp_dir / runs.MACHINE).read_bytes() == b'{"cpu_count": 2}\n'
    assert "4 file(s) saved" in result.output


def test_status_lists_runs_and_reports_unknown_ones(monkeypatch) -> None:
    patch_volume(monkeypatch, {"R/manifest.json": manifest("uniform")})
    listed = CliRunner().invoke(cli.main, ["status"])
    assert listed.exit_code == 0 and listed.output.strip() == "R"
    shown = CliRunner().invoke(cli.main, ["status", "R"])
    assert shown.exit_code == 0 and "uniform-d3-s0" in shown.output
    missing = CliRunner().invoke(cli.main, ["status", "nope"])
    assert missing.exit_code != 0 and "no run 'nope'" in missing.output


def test_container_limit_leaves_room_for_libraries_and_runtime() -> None:
    from ops.cgroup import EVAL_MEMORY_BYTES

    assert runs.MEMORY_CAP_BYTES == EVAL_MEMORY_BYTES
    assert runs.CONTAINER_MEMORY_MIB * MIB > runs.MEMORY_CAP_BYTES + 200 * MIB


def test_run_ids_are_unique_and_sortable_by_time() -> None:
    first, second = runs.new_run_id(), runs.new_run_id()
    assert first != second and first[:15] <= second[:15]


def test_image_python_matches_the_built_rust_extension() -> None:
    built = list(
        (modal_runtime.REPO_ROOT / "src" / "enn").glob("enn_rust.cpython-*.so")
    )
    if not built:
        pytest.skip("no locally built Rust extension in src/enn")
    tag = "cpython-" + modal_runtime.local_python_version().replace(".", "")
    assert any(path.name.startswith(f"enn_rust.{tag}-") for path in built)


def test_modal_helpers_do_not_import_modal() -> None:
    code = (
        "import sys; sys.modules['modal'] = None; "
        "import ops.lnn_scaling_modal as r, ops.modal_runtime as m; "
        "assert 'ok' in m.format_result('x', 0, ''); "
        "assert r.experiment_grid(['uniform'], [3], [0])[0].name == 'uniform-d3-s0'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(Path(modal_runtime.REPO_ROOT)),
    )
    assert result.returncode == 0, result.stderr


def test_modal_cpu_limit_equals_its_request_and_the_local_cap() -> None:
    from ops.cgroup import EVAL_CPUS

    assert modal_runtime.MODAL_CPU == (EVAL_CPUS, EVAL_CPUS) == (1, 1)
