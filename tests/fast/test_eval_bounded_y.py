from __future__ import annotations

import tempfile

import numpy as np
import pytest
from scipy.stats import norm

from evals.harness import bounded_y as mod
from evals.harness import metric_12d
from evals.harness.metrics import gaussian_loglik, predictive_loglik
from ops.evaluate import list_eval_names, load_evaluate

TINY = metric_12d.Metric12dConfig(
    n_grid=(1, 3, 10),
    num_test=20,
    batch=8,
    k=4,
    num_fit_candidates=4,
    num_fit_samples=4,
    num_seeds=1,
)
TWO_SIDED = {"uniform", "beta", "triangular", "bernoulli", "binomial"}
ONE_SIDED = {"poisson", "exponential", "gamma", "lognormal", "pareto"}


def test_dgp_names_cover_two_sided_and_both_sides_of_one_sided() -> None:
    expected = TWO_SIDED | {"truncnorm_two_sided"}
    for base in ONE_SIDED | {"truncnorm_one_sided"}:
        expected |= {f"{base}_lower", f"{base}_upper"}
    assert set(mod.DGPS) == expected
    assert len(mod.DGPS) == 18


@pytest.mark.parametrize("name", sorted(mod.DGPS))
def test_samples_respect_bounds_and_one_side_is_open(name: str) -> None:
    dgp = mod.DGPS[name]
    x, y = mod.make_data_fn(dgp)(500, np.random.default_rng(0))
    assert x.shape == (500, mod.NUM_DIM) and y.shape == (500, 1)
    assert np.all((y >= dgp.lo) & (y <= dgp.hi))
    assert dgp.y_bounds.shape == (1, 2)
    if name.endswith("_lower"):
        assert np.isfinite(dgp.lo) and dgp.hi == np.inf
    elif name.endswith("_upper"):
        assert dgp.lo == -np.inf and np.isfinite(dgp.hi)
    else:
        assert np.isfinite(dgp.lo) and np.isfinite(dgp.hi)


@pytest.mark.parametrize("base", sorted(ONE_SIDED | {"truncnorm_one_sided"}))
def test_upper_version_is_negated_lower(base: str) -> None:
    lower, upper = mod.DGPS[f"{base}_lower"], mod.DGPS[f"{base}_upper"]
    _, y_lo = mod.make_data_fn(lower)(50, np.random.default_rng(2))
    _, y_up = mod.make_data_fn(upper)(50, np.random.default_rng(2))
    assert np.array_equal(y_up, -y_lo)
    assert (upper.lo, upper.hi) == (-lower.hi, -lower.lo)


def test_y_depends_on_latent() -> None:
    x, y = mod.make_data_fn(mod.DGPS["bernoulli"])(4000, np.random.default_rng(1))
    u = mod.latent_u(x)
    assert np.all((u >= 0) & (u <= 1))
    assert np.corrcoef(u, y[:, 0])[0, 1] > 0.3


def test_predictive_loglik_is_gaussian_when_unbounded_and_censored_when_bounded() -> (
    None
):
    y = np.array([[0.0], [0.5]])
    mu = np.array([[0.1], [0.4]])
    se = np.array([[0.2], [0.3]])
    assert predictive_loglik(y, mu, se, None) == pytest.approx(
        gaussian_loglik(y, mu, se)
    )
    bounded = predictive_loglik(y, mu, se, np.array([[0.0, 1.0]]))
    at_bound = norm.logcdf((0.0 - 0.1) / 0.2)
    inside = norm.logpdf(0.5, loc=0.4, scale=0.3)
    assert bounded == pytest.approx((at_bound + inside) / 2)


def test_data_dim_reports_data_width() -> None:
    assert metric_12d.data_dim(metric_12d.make_data) == metric_12d.NUM_DIM
    assert metric_12d.data_dim(mod.make_data_fn(mod.DGPS["beta"])) == mod.NUM_DIM


def test_streamed_model_forwards_y_bounds() -> None:
    dgp = mod.DGPS["poisson_upper"]
    x, y = mod.make_data_fn(dgp)(12, np.random.default_rng(3))
    with tempfile.TemporaryDirectory() as work_dir:
        streamed = metric_12d.StreamedModel("bpann_disk", work_dir, TINY, dgp.y_bounds)
        streamed.advance(x, y, 0, 12)
        mu, se, _ = streamed.query(x[:3])
        post = streamed.model.posterior(x[:3], params=streamed.params)
    assert np.array_equal(post.y_bounds, dgp.y_bounds)
    assert mu.shape[0] == 3 and np.all(se > 0)


def test_short_config_sweeps_log_grid_with_1000_oos_points() -> None:
    assert mod.SHORT_CONFIG.n_grid == (1, 3, 10, 30, 100, 300, 1000, 3000, 10000)
    assert mod.SHORT_CONFIG.num_test == 1000


def test_run_bounded_tiny_prints_eval_lines_from_n_equals_1(
    capsys: pytest.CaptureFixture[str],
) -> None:
    summaries = mod.run_bounded("binomial", TINY)
    out = capsys.readouterr().out
    assert out.startswith("dgp=binomial y_bounds_[0,10]\n")
    assert f"num_dim={mod.NUM_DIM} " in out
    assert [s.num_obs for s in summaries] == list(TINY.n_grid)
    for s in summaries:
        assert np.isfinite(s.loglik.mean) and np.isfinite(s.nrmse.mean)
        assert s.add_s.mean > 0 and s.query_s.mean > 0
    assert out.count("EVAL: problem = binomial model = bpann_disk n = ") == 3


def test_each_eval_module_runs_its_own_dgp(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(mod, "run_bounded", seen.append)
    names = list_eval_names("short/ybounds_")
    for eval_id in names:
        load_evaluate(eval_id)()
    assert sorted(seen) == sorted(mod.DGPS)
    assert sorted(n.removeprefix("short/ybounds_") for n in names) == sorted(seen)
