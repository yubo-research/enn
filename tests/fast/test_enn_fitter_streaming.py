from __future__ import annotations

from evals.harness.work_dirs import fresh_work_dir


def test_fit_after_every_add_uses_num_fit_candidates_one():
    import numpy as np

    from enn.enn.enn_class import EpistemicNearestNeighbors
    from enn.enn.enn_fitter import ENNStatefulFitter
    from enn.enn.enn_params import ENNParams

    rng = np.random.default_rng(7)
    x_all = rng.standard_normal((12, 2))
    y_all = rng.standard_normal((12, 1))
    yvar_all = 0.01 * np.ones_like(y_all)

    model = EpistemicNearestNeighbors(
        np.empty((0, 2)),
        np.empty((0, 1)),
        np.empty((0, 1)),
        work_dir=fresh_work_dir(),
    )
    fitter = ENNStatefulFitter(
        k=3, seed=int(np.random.default_rng(7).integers(2**63 - 1))
    )
    params: ENNParams | None = None
    for row_x, row_y, row_yvar in zip(x_all, y_all, yvar_all):
        row_x = row_x.reshape(1, -1)
        row_y = row_y.reshape(1, -1)
        row_yvar = row_yvar.reshape(1, -1)
        model.add(row_x, row_y, row_yvar)
        params = fitter.ask(
            model,
            num_fit_candidates=1,
            num_fit_samples=8,
            params_warm_start=params,
        )
    assert isinstance(params, ENNParams)
    assert params.k_num_neighbors == 3
    assert np.isfinite(params.epistemic_variance_scale)


def test_model_add_returns_nothing():
    import numpy as np

    from enn.enn.enn_class import EpistemicNearestNeighbors

    model = EpistemicNearestNeighbors(
        np.empty((0, 2)), np.empty((0, 1)), work_dir=fresh_work_dir()
    )
    assert model.add(np.zeros((1, 2)), np.zeros((1, 1))) is None
    assert len(model) == 1


def test_model_scale_tracks_natural_y_under_censoring():
    import numpy as np

    from enn.enn.enn_class import EpistemicNearestNeighbors

    rng = np.random.default_rng(0)
    x = rng.standard_normal((12, 2))
    y = np.clip(1.3 * rng.random((12, 1)) - 0.4, 0.0, 1.0)
    assert np.any(y == 0.0), "the fixture keeps some observations on the bound"
    bounds = __import__('enn').Censored(0.0, 1.0)
    want = float(y.std(ddof=0))

    model = EpistemicNearestNeighbors(
        x[:6], y[:6], families=bounds, work_dir=fresh_work_dir()
    )
    model.add(x[6:], y[6:])
    got = float(model._y_scale.ravel()[0])
    assert abs(got - want) < 1e-12, f"natural scale: got {got} want {want}"


def test_model_rejects_y_outside_the_censored_support():
    import numpy as np
    import pytest

    from enn.enn.enn_class import EpistemicNearestNeighbors

    model = EpistemicNearestNeighbors(
        np.array([[0.0, 0.0]]),
        np.array([[0.5]]),
        families=__import__('enn').Censored(0.0, 1.0),
        work_dir=fresh_work_dir(),
    )
    with pytest.raises(ValueError, match="outside the support"):
        model.add(np.array([[1.0, 1.0]]), np.array([[1.5]]))
