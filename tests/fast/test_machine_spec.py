from __future__ import annotations

from pathlib import Path

from ops import machine_spec as ms

REPO_ROOT = Path(__file__).resolve().parents[2]

CPUINFO = """processor\t: 0
vendor_id\t: AuthenticAMD
cpu family\t: 23
model\t\t: 49
model name\t: AMD EPYC 7R32
cpu MHz\t\t: 3285.666
cache size\t: 512 KB
flags\t\t: fpu sse avx2

processor\t: 1
vendor_id\t: AuthenticAMD
flags\t\t: fpu sse avx2
"""


def test_cpuinfo_gives_the_first_processor_and_the_count() -> None:
    info = ms.parse_cpuinfo(CPUINFO)
    assert info["vendor_id"] == "AuthenticAMD" and info["model name"] == "AMD EPYC 7R32"
    assert info["cpu MHz"] == "3285.666" and info["cache size"] == "512 KB"
    assert info["flags"] == ["fpu", "sse", "avx2"] and info["processors"] == 2
    assert ms.parse_cpuinfo("") == {"flags": [], "processors": 0}


def test_meminfo_is_in_bytes() -> None:
    text = "MemTotal:       8000 kB\nMemFree:        100 kB\nDirty:  4 kB\n"
    assert ms.parse_meminfo(text) == {"MemTotal": 8000 * 1024, "MemFree": 100 * 1024}


def test_platform_env_keeps_modal_fields_but_never_credentials() -> None:
    env = {
        "MODAL_REGION": "us-east",
        "MODAL_TOKEN_SECRET": "x",
        "MODAL_API_KEY": "y",
        "HOME": "/root",
    }
    assert ms.platform_env(env) == {"MODAL_REGION": "us-east"}


def test_quota_reads_cgroup_v1_and_v2_and_no_quota() -> None:
    assert ms.quota_cpus({"v1_quota_us": "50000", "v1_period_us": "100000"}) == 0.5
    assert ms.quota_cpus({"v2_max": "100000 100000"}) == 1.0
    assert ms.quota_cpus({"v2_max": "max 100000"}) is None
    assert ms.quota_cpus({"v1_quota_us": "-1", "v1_period_us": "100000"}) is None
    assert ms.quota_cpus({"v1_quota_us": None, "v1_period_us": None}) is None


def measured(cpus: float, workers: int = 2) -> dict[str, float]:
    return {"workers": workers, "cpus_in_use": cpus, "iterations_per_s": 1.0}


def test_violations_name_a_loose_quota_and_concurrency_over_the_limit() -> None:
    assert ms.cpu_limit_violations(1.0, [measured(1.0, 1), measured(1.04)], 1) == []
    assert ms.cpu_limit_violations(None, [measured(1.0)], 1) == []
    problems = ms.cpu_limit_violations(16.125, [measured(1.98)], 1)
    assert problems == [
        "cgroup quota allows 16.125 CPUs, expected 1",
        "2 busy workers ran on 1.98 CPUs at once, expected at most 1",
    ]


def test_a_busy_loop_is_on_a_cpu_most_of_the_time() -> None:
    fraction, iterations = ms.on_cpu_fraction(0.05)
    assert 0 < fraction <= 1 and iterations > 1000


def test_concurrency_of_one_worker_is_at_most_one_cpu() -> None:
    m = ms.measure_concurrency(1, 0.1, REPO_ROOT)
    assert m["workers"] == 1 and 0 < m["cpus_in_use"] <= 1
    assert m["iterations_per_s"] > 0


def test_machine_spec_and_its_summary(monkeypatch) -> None:
    monkeypatch.setenv("MODAL_REGION", "test-region")
    spec = ms.machine_spec(disk_paths=["/", "/no/such/dir"])
    assert spec["cpu_count"] >= 1 and set(spec["disks"]) == {"/"}
    assert spec["env"]["MODAL_REGION"] == "test-region"
    assert spec["packages"]["click"] is not None
    spec["cpu_check"] = {
        "quota_cpus": 1.0,
        "measured": [measured(1.5)],
        "violations": ["too many"],
    }
    text = "\n".join(ms.summary_lines(spec))
    assert "test-region" in text and "cgroup quota 1.0 CPU" in text
    assert "2 busy worker(s) -> 1.50 CPUs in use" in text
    assert text.endswith("CPU LIMIT VIOLATION: too many")
