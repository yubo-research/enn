"""The optimizer compares new variance scales with the current ones before every model-based ask."""

import json

import numpy as np
import pytest

from enn import ENNFitConfig, ENNSurrogateConfig, create_optimizer, turbo_enn_config

NUM_ASKS = 20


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
def test_asks_tune_the_scales_unless_they_are_frozen(tmp_path, samples, tuned):
    fit = ENNFitConfig(num_fit_samples=samples)
    optimizer = _optimizer_after_one_tell(tmp_path / "run", fit)
    seen = {_saved_scales(tmp_path / "run")}
    for _ in range(NUM_ASKS):
        optimizer.ask(1)
        seen.add(_saved_scales(tmp_path / "run"))
    assert (len(seen) > 1) == tuned


def test_telemetry_reports_the_tuning_time_of_the_last_ask(tmp_path):
    optimizer = _optimizer_after_one_tell(
        tmp_path / "run", ENNFitConfig(num_fit_samples=5)
    )
    assert optimizer.telemetry().dt_tune == 0.0
    optimizer.ask(1)
    telemetry = optimizer.telemetry()
    assert 0.0 < telemetry.dt_tune < telemetry.dt_gen
