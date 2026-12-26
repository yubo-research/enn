"""The optimizer updates the variance scales before a query, and only after new rows."""

import json

import numpy as np
import pytest

from enn import ENNFitConfig, ENNSurrogateConfig, create_optimizer, turbo_enn_config

NUM_ROUNDS = 20


def _optimizer_after_one_tell(work_dir, fit):
    config = turbo_enn_config(enn=ENNSurrogateConfig(k=3, fit=fit), num_init=8)
    optimizer = create_optimizer(
        bounds=np.array([[0.0, 1.0]] * 3), config=config, seed=2, work_dir=work_dir
    )
    x = optimizer.ask(8)
    optimizer.tell(x, np.sin(5.0 * x[:, :1]) + x[:, 1:2])
    return optimizer


def _saved_scales(work_dir):
    state = json.loads((work_dir / "optimizer_state.json").read_text())
    params = state["surrogate"]["params"]
    return params["epistemic_variance_scale"], params["aleatoric_variance_scale"]


@pytest.mark.parametrize("samples, tuned", [(5, True), (None, False)])
def test_new_rows_update_the_scales_unless_they_are_frozen(tmp_path, samples, tuned):
    optimizer = _optimizer_after_one_tell(
        tmp_path / "run", ENNFitConfig(num_fit_samples=samples)
    )
    seen = set()
    for _ in range(NUM_ROUNDS):
        x = optimizer.ask(1)
        scales = _saved_scales(tmp_path / "run")
        optimizer.ask(1)
        assert _saved_scales(tmp_path / "run") == scales, "no rows were added"
        seen.add(scales)
        optimizer.tell(x, np.sin(5.0 * x[:, :1]) + x[:, 1:2])
    assert (len(seen) > 1) == tuned


def test_telemetry_reports_the_tuning_time_since_the_last_tell(tmp_path):
    optimizer = _optimizer_after_one_tell(
        tmp_path / "run", ENNFitConfig(num_fit_samples=5)
    )
    spent = optimizer.telemetry().dt_tune
    assert spent > 0.0, "tell returns predictions, which need the fit"
    optimizer.ask(1)
    assert optimizer.telemetry().dt_tune >= spent
