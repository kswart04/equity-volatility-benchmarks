"""Catch wrong GARCH horizons, future-return leakage and score unit errors."""
import numpy as np
import pytest
from benchmark.baselines import garch_forecasts, score, fit_garch


def test_garch_uses_observed_return_at_origin_and_averages_five_variances():
    # At t=0: next variance=1+.2*2^2+.5*4=3.8; future recursion=1+.7*h.
    r = np.array([2., 9.])
    actual = garch_forecasts(r, omega=1., alpha=.2, beta=.5, initial_variance=4.)
    expected_variances = np.array([3.8, 3.66, 3.562, 3.4934, 3.44538])
    assert actual[0] == pytest.approx(np.sqrt(expected_variances.mean()*252)/100)
    assert actual[1] > actual[0]


def test_future_returns_cannot_change_earlier_garch_predictions():
    r = np.array([1., -2., 3., -4., 1.])
    a = garch_forecasts(r, omega=.1, alpha=.1, beta=.8, initial_variance=2.)
    r[3:] *= 100
    b = garch_forecasts(r, omega=.1, alpha=.1, beta=.8, initial_variance=2.)
    np.testing.assert_array_equal(a[:3], b[:3])


def test_metrics_use_volatility_for_errors_and_variance_for_qlike():
    m = score(np.array([.1, .2]), np.array([.2, .1]))
    assert m["rmse"] == pytest.approx(.1)
    assert m["mae"] == pytest.approx(.1)
    # ratio=target_variance / predicted_variance; ratio-log(ratio)-1
    assert m["qlike"] == pytest.approx(1.125)
    assert np.isfinite(score(np.array([0.]), np.array([0.]))["qlike"])
    with pytest.raises(ValueError): score(np.array([.1]), np.array([np.nan]))


def test_garch_parameters_are_fitted_to_training_only():
    rng = np.random.default_rng(42)
    r = rng.normal(0, 1., 800)
    params = fit_garch(r[:500])
    assert params["fit_observations"] == 500
    assert params["convergence_flag"] == 0
    assert params["omega"] > 0
    assert params["alpha"] + params["beta"] <= 1.00001
