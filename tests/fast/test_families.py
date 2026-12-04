"""Tests for per-metric likelihood families (Censored and the count families) from Python."""

from __future__ import annotations

import numpy as np
import pytest

from enn import (
    Bernoulli,
    Binomial,
    Censored,
    ENNDistribution,
    ENNNormal,
    EpistemicNearestNeighbors,
    Gaussian,
    Poisson,
)
from enn.enn.enn_params import ENNParams
from enn.enn.likelihood import from_spec, to_spec
from enn.turbo.config import ENNFitConfig, ENNSurrogateConfig, turbo_enn_config
from enn.turbo.rust_optimizer import create_optimizer
from evals.harness.work_dirs import fresh_work_dir

UNIT = Censored(0.0, 1.0)
PARAMS = ENNParams(
    k_num_neighbors=2, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.0
)


def test_observations_on_the_bounds_are_accepted_and_stored_as_given():
    train_x = np.array([[0.0], [1.0], [0.5]], dtype=float)
    train_y = np.array([[0.0], [1.0], [0.4]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, families=UNIT, work_dir=fresh_work_dir()
    )
    np.testing.assert_array_equal(model._train_y, train_y)
    _, stored, _ = model.train_rows_at([0, 1, 2])
    np.testing.assert_array_equal(stored, train_y)
    assert float(model._y_scale.ravel()[0]) == pytest.approx(train_y.std())


def test_y_outside_the_closed_interval_is_rejected():
    with pytest.raises(ValueError, match="outside the support"):
        EpistemicNearestNeighbors(
            np.array([[0.0]], dtype=float),
            np.array([[-1e-9]], dtype=float),
            families=UNIT,
            work_dir=fresh_work_dir(),
        )
    model = EpistemicNearestNeighbors(
        np.array([[0.0]], dtype=float),
        np.array([[0.5]], dtype=float),
        families=Censored(0.0, np.inf),
        work_dir=fresh_work_dir(),
    )
    model.add(np.array([[0.5]]), np.array([[0.0]]))
    with pytest.raises(ValueError, match="outside the support"):
        model.add(np.array([[1.0]]), np.array([[-0.5]]))


def test_family_count_must_match_metric_count():
    with pytest.raises(ValueError, match="1 likelihood families for 2 metrics"):
        EpistemicNearestNeighbors(
            np.array([[0.0], [1.0]], dtype=float),
            np.array([[0.1, 0.2], [0.3, 0.4]], dtype=float),
            families=[UNIT],
            work_dir=fresh_work_dir(),
        )
    with pytest.raises(ValueError):
        EpistemicNearestNeighbors(
            np.array([[0.0]]), np.array([[0.5]]), families=Censored(1.0, 0.0),
            work_dir=fresh_work_dir(),
        )


def test_posterior_intervals_and_samples_are_clipped_but_mu_is_the_latent_mean():
    train_x = np.array([[0.0], [0.1], [0.2], [1.0]], dtype=float)
    train_y = np.array([[0.0], [0.0], [0.0], [1.0]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, families=UNIT, work_dir=fresh_work_dir()
    )
    post = model.posterior(np.array([[0.05], [0.9]]), params=PARAMS)
    assert post.families == (UNIT,)
    lower, upper = post.confidence_bounds(0.95)
    assert lower[0, 0] == 0.0, "three zero neighbours put mass on the lower bound"
    assert np.all((lower >= 0.0) & (upper <= 1.0))
    assert np.all(lower <= np.clip(post.mu, 0.0, 1.0))
    assert np.all(upper >= np.clip(post.mu, 0.0, 1.0))
    draws = post.sample(64, seed=0)
    assert draws.shape == (*post.mu.shape, 64)
    assert np.all((draws >= 0.0) & (draws <= 1.0))
    assert np.any(draws[0] == 0.0), "samples must reproduce the mass on the bound"
    fn_draws, _ = model.posterior_function_draw(
        np.array([[0.05]]), params=PARAMS, function_seeds=list(range(16))
    )
    assert np.all((fn_draws >= 0.0) & (fn_draws <= 1.0))


def test_unbounded_default_matches_identity():
    train_x = np.array([[0.0], [1.0]], dtype=float)
    train_y = np.array([[1.0], [2.0]], dtype=float)
    model = EpistemicNearestNeighbors(train_x, train_y, work_dir=fresh_work_dir())
    post = model.posterior(train_x, params=PARAMS)
    assert post.families == (Gaussian(),)
    draws = post.sample(8, seed=1)
    assert np.isfinite(draws).all()


def test_optimizer_accepts_tells_on_the_bounds():
    cfg = turbo_enn_config(
        enn=ENNSurrogateConfig(k=2, fit=ENNFitConfig(num_fit_samples=5), families=UNIT),
        num_init=2,
    )
    opt = create_optimizer(
        bounds=np.array([[0.0, 1.0]], dtype=float),
        config=cfg,
        seed=7,
        work_dir=fresh_work_dir(),
    )
    x = opt.ask(2)
    y = np.array([[0.0], [1.0]], dtype=float)
    opt.tell(x, y)
    np.testing.assert_array_equal(opt.y_obs.view(), y)
    x2 = opt.ask(1)
    assert x2.shape == (1, 1)


def test_disk_reopen_loads_families(tmp_path):
    work = tmp_path / "enn_yb"
    train_x = np.array([[0.0], [1.0]], dtype=float)
    train_y = np.array([[0.0], [0.8]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, families=UNIT, work_dir=str(work)
    )
    model.persist_index_to_disk()
    del model

    reopened = EpistemicNearestNeighbors.open(work)
    np.testing.assert_allclose(reopened._train_y, train_y)
    assert reopened.families == (UNIT,)


def test_multi_metric_bounds():
    bounds = [Censored(0.0, 1.0), Censored(0.0, np.inf)]
    train_x = np.array([[0.0], [1.0]], dtype=float)
    train_y = np.array([[0.0, 1.5], [1.0, 0.0]], dtype=float)
    model = EpistemicNearestNeighbors(
        train_x, train_y, families=bounds, work_dir=fresh_work_dir()
    )
    np.testing.assert_allclose(model._train_y, train_y)
    post = model.posterior(train_x, params=PARAMS)
    assert post.mu.shape[-1] == 2
    lower, upper = post.confidence_bounds(0.8)
    assert np.all(lower[..., 0] >= 0.0) and np.all(upper[..., 0] <= 1.0)
    assert np.all(lower[..., 1] >= 0.0) and np.all(np.isfinite(upper[..., 1]))


def test_all_zero_metric_fits_and_predicts_finitely():
    from enn.enn.enn_fitter import ENNStatefulFitter

    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=(20, 1))
    y = np.zeros((20, 1), dtype=float)
    model = EpistemicNearestNeighbors(
        x, y, families=Censored(0.0, np.inf), work_dir=fresh_work_dir()
    )
    params = ENNStatefulFitter(k=5, seed=0).ask(
        model, num_fit_candidates=10, num_fit_samples=10
    )
    post = model.posterior(np.array([[0.25], [0.75]]), params=params)
    lo, hi = post.confidence_bounds(0.9)
    draws = post.sample(64, seed=1)
    assert np.all(lo == 0.0) and np.all(np.isfinite(hi)) and np.all(hi >= 0.0)
    assert np.all(np.isfinite(draws)) and np.all(draws >= 0.0)



def _count_data(n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, size=(n, 1))
    p = 0.1 + 0.8 * x[:, 0]
    y = np.c_[rng.binomial(1, p), rng.binomial(10, p), rng.poisson(1.0 + 4.0 * x[:, 0])]
    return x, y.astype(float)


def test_count_families_accept_names_and_return_a_distribution():
    x, y = _count_data()
    model = EpistemicNearestNeighbors(
        x, y, families=["bernoulli", ("binomial", 10), "poisson"], work_dir=fresh_work_dir()
    )
    assert model.families == (Bernoulli(), Binomial(10), Poisson())
    params = ENNParams(
        k_num_neighbors=10, epistemic_variance_scale=10.0, aleatoric_variance_scale=1.0
    )
    post = model.posterior(np.array([[0.1], [0.9]]), params=params)
    assert isinstance(post, ENNDistribution) and not isinstance(post, ENNNormal)
    mean = post.mean()
    assert np.all(mean[0] < mean[1]), "every count metric increases with x"
    lo, hi = post.confidence_bounds(0.9, "aleatoric")
    assert np.all(lo == np.round(lo)) and np.all(hi == np.round(hi))
    assert np.all(hi[:, 0] <= 1.0) and np.all(hi[:, 1] <= 10.0)


def test_count_families_reject_non_counts_and_yvar():
    x, y = _count_data()
    with pytest.raises(ValueError, match="outside the support"):
        EpistemicNearestNeighbors(x, y + 0.5, families=[Bernoulli(), Binomial(10), Poisson()],
                                  work_dir=fresh_work_dir())
    with pytest.raises(ValueError, match="train_yvar"):
        EpistemicNearestNeighbors(x, y, train_yvar=np.ones_like(y),
                                  families=[Bernoulli(), Binomial(10), Poisson()],
                                  work_dir=fresh_work_dir())


def test_count_families_fit_and_calibrate():
    from enn.enn.enn_fitter import ENNStatefulFitter

    x, y = _count_data(200, seed=3)
    model = EpistemicNearestNeighbors(x, y[:, 2:], families=Poisson(), work_dir=fresh_work_dir())
    params = ENNStatefulFitter(k=10, seed=0).ask(
        model, num_fit_candidates=12, num_fit_samples=40, affine_calibrate=True
    )
    assert params.aleatoric_variance_scale in (0.1, 0.3, 1.0, 3.0, 10.0)
    post = model.posterior(np.array([[0.5]]), params=params)
    assert 1.5 < float(post.mean()[0, 0]) < 5.5
    assert np.isfinite(post.log_prob(np.array([[3.0]]))).all()


def test_optimizer_runs_with_a_count_family():
    cfg = turbo_enn_config(
        enn=ENNSurrogateConfig(k=3, fit=ENNFitConfig(num_fit_samples=5), families=Poisson()),
        num_init=4,
    )
    opt = create_optimizer(
        bounds=np.array([[0.0, 1.0]], dtype=float), config=cfg, seed=7, work_dir=fresh_work_dir()
    )
    rng = np.random.default_rng(0)
    for _ in range(4):
        x = opt.ask(2)
        opt.tell(x, rng.poisson(1.0 + 5.0 * x).astype(float))
    assert opt.ask(1).shape == (1, 1)
    with pytest.raises(ValueError, match="outside the support"):
        opt.tell(opt.ask(1), np.array([[0.5]]))


def test_censored_mass_on_a_saturated_bound_is_not_capped_at_one_half():
    rng = np.random.default_rng(0)
    model = EpistemicNearestNeighbors(
        rng.uniform(size=(20, 2)), np.ones((20, 1)), families=UNIT, work_dir=fresh_work_dir()
    )
    from enn.enn.enn_fitter import ENNStatefulFitter

    params = ENNStatefulFitter(k=5, seed=0).ask(model, num_fit_candidates=10, num_fit_samples=20)
    post = model.posterior(np.array([[0.5, 0.5]]), params=params)
    # Before the fix this was exactly 0.5: the latent mean was an average of values <= hi.
    assert float(np.exp(post.log_prob(np.ones((1, 1))))[0, 0]) > 0.9
    assert post.mean()[0, 0] == 1.0


@pytest.mark.parametrize("num_trials", [2.5, True, "3", None])
def test_binomial_rejects_values_that_are_not_integers(num_trials):
    with pytest.raises(TypeError, match="must be an integer"):
        Binomial(num_trials)
    with pytest.raises(TypeError, match="must be an integer"):
        EpistemicNearestNeighbors(
            np.zeros((1, 1)), np.zeros((1, 1)), families=("binomial", num_trials),
            work_dir=fresh_work_dir(),
        )


def test_binomial_accepts_numpy_integers_and_bernoulli_has_one_trial():
    assert Binomial(np.int64(4)) == Binomial(4)
    assert to_spec(Binomial(4)) == ("binomial", 4, None, None)
    assert Bernoulli() == Binomial(1)
    assert hash(Bernoulli()) == hash(Binomial(1))
    with pytest.raises(TypeError):
        Bernoulli(3)
    with pytest.raises(ValueError, match="num_trials >= 1"):
        EpistemicNearestNeighbors(
            np.zeros((1, 1)), np.zeros((1, 1)), families=Binomial(0), work_dir=fresh_work_dir()
        )


@pytest.mark.parametrize("bounds", [(0.0, -np.inf), (np.inf, 1.0), (-np.inf, -np.inf)])
def test_censored_rejects_a_wrong_signed_infinite_bound(bounds):
    with pytest.raises(ValueError, match="Censored bounds"):
        EpistemicNearestNeighbors(
            np.zeros((1, 1)), np.full((1, 1), 0.5), families=Censored(*bounds),
            work_dir=fresh_work_dir(),
        )


@pytest.mark.parametrize("shift", [-30.0, 10.0, 1000.0])
def test_censored_predictions_shift_with_the_data_and_bounds(shift):
    # Adding c to y and to both bounds must shift every prediction by c, as it does for Gaussian.
    # Before the fix the latent mean was pulled toward raw y = 0 wherever all neighbours sat on a bound.
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(60, 2))
    y = np.clip(3.0 * np.sin(4.0 * x[:, :1]) + x[:, 1:] - 1.0, 0.0, 1.0)
    xq = rng.uniform(size=(40, 2))
    yq = rng.uniform(size=(40, 1))
    params = ENNParams(k_num_neighbors=4, epistemic_variance_scale=1.0, aleatoric_variance_scale=0.1)

    def predict(c):
        model = EpistemicNearestNeighbors(
            x, y + c, families=Censored(c, c + 1.0), work_dir=fresh_work_dir()
        )
        post = model.posterior(xq, params=params)
        return post.latent_mean() - c, post.se, post.log_prob(yq + c), post.idx

    (mu0, se0, lp0, idx), (mu, se, lp, _) = predict(0.0), predict(shift)
    all_lo = (y[idx.astype(int), 0] <= 0.0).all(axis=1)
    assert all_lo.any(), "the test needs query points whose neighbours are all on the lower bound"
    np.testing.assert_allclose(mu, mu0, atol=1e-5)
    np.testing.assert_allclose(se, se0, rtol=1e-5)
    np.testing.assert_allclose(lp, lp0, atol=1e-4)


@pytest.mark.parametrize(
    "family",
    [Gaussian(), Censored(0.0), Censored(hi=2.0), Censored(0.0, 1.0), Bernoulli(),
     Binomial(1), Binomial(10), Poisson()],
)
def test_every_family_round_trips_through_the_model_unchanged(family):
    assert from_spec(to_spec(family)) == family
    y = np.full((3, 1), 1.0)
    model = EpistemicNearestNeighbors(
        np.arange(3.0)[:, None], y, families=[family], work_dir=fresh_work_dir()
    )
    assert model.families == (family,)
