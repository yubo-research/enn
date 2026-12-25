import os
import signal
import time

import numpy as np
import pytest

from enn import ENNParams, EpistemicNearestNeighbors

CHILD_SECONDS = 20


def _exit_status_within(pid: int, seconds: float) -> int | None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return status
        time.sleep(0.02)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_can_run_a_batch_query_after_its_parent_did(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(18_000, 3))
    model = EpistemicNearestNeighbors(
        x, x.sum(axis=1, keepdims=True), work_dir=tmp_path / "store"
    )
    params = ENNParams(
        k_num_neighbors=5, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1
    )
    queries = rng.uniform(size=(500, 3))
    expected = model.posterior(queries, params=params).mu

    pid = os.fork()
    if pid == 0:
        same = np.array_equal(model.posterior(queries, params=params).mu, expected)
        os._exit(0 if same else 1)
    status = _exit_status_within(pid, CHILD_SECONDS)
    assert status is not None, "the child hung: search threads must not outlive a call"
    assert os.waitstatus_to_exitcode(status) == 0, "the child got different answers"
