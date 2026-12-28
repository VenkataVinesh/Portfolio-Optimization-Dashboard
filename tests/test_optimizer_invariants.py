"""Portfolio invariants on hand-computed synthetic returns."""

import numpy as np
import pytest

from backtest import covariance, rolling_backtest
from optimization import OptimizationError, max_sharpe, min_variance, performance, sharpe


def assert_portfolio(w, assets):
    assert w.shape == (assets,)
    assert np.isfinite(w).all()
    assert w.sum() == pytest.approx(1.0, abs=1e-8)
    assert ((0 <= w) & (w <= 1)).all()


def test_diagonal_covariance_gives_inverse_variance_weights():
    history = np.array([
        [0.15, 0.30, 0.60],
        [0.15, 0.10, 0.20],
        [0.05, 0.30, 0.20],
        [0.05, 0.10, 0.60],
    ])
    # Orthogonal deviations of +/- 0.05, 0.10 and 0.20 over four observations.
    variances = np.array([0.01, 0.04, 0.16]) / 3
    cov = covariance(history)
    np.testing.assert_allclose(cov, np.diag(variances), atol=1e-15)
    mu = history.mean(axis=0)
    assert_portfolio(max_sharpe(mu, cov), 3)
    w = min_variance(mu, cov)
    assert_portfolio(w, 3)
    precision = 1 / variances
    np.testing.assert_allclose(w, precision / precision.sum(), atol=1e-5)


def test_metrics_on_correlated_returns():
    history = np.array([[0.00, 0.02], [0.10, 0.10], [0.20, 0.06]])
    w = np.array([0.25, 0.75])
    mu, cov = history.mean(axis=0), covariance(history)
    # Portfolio returns are 0.015, 0.100 and 0.095, with mean 0.070.
    vol = np.sqrt((0.055**2 + 0.030**2 + 0.025**2) / 2)
    assert performance(w, mu, cov) == pytest.approx((0.07, vol))
    assert sharpe(w, mu, cov, rf=0.01) == pytest.approx(0.06 / vol)


@pytest.mark.parametrize("history", [
    pytest.param([[0.00, 0.00], [0.10, 0.20], [0.20, 0.40]], id="collinear"),
    pytest.param([[0.00, 0.00], [0.00, 0.10], [0.00, 0.20]], id="constant"),
])
@pytest.mark.parametrize("optimizer, expected", [
    (min_variance, [1, 0]),
    (max_sharpe, [0, 1]),
])
def test_singular_covariance_corner_weights(history, optimizer, expected):
    history = np.array(history)
    w = optimizer(history.mean(axis=0), covariance(history))
    assert_portfolio(w, 2)
    np.testing.assert_allclose(w, expected, atol=1e-5)


@pytest.mark.parametrize("optimizer", [min_variance, max_sharpe])
def test_equal_means_give_inverse_variance_weights(optimizer):
    history = np.array([[0.00, 0.0625], [0.125, 0.25], [0.25, 0.0625]])
    # Equal positive excess returns and diagonal variances in the ratio 4:3.
    w = optimizer(history.mean(axis=0), covariance(history))
    assert_portfolio(w, 2)
    np.testing.assert_allclose(w, [3 / 7, 4 / 7], atol=1e-5)


def test_max_sharpe_rejects_riskless_asset_above_risk_free_rate():
    history = np.array([[0.125, 0.0], [0.125, 0.125], [0.125, 0.25]])
    with pytest.raises(OptimizationError):
        max_sharpe(history.mean(axis=0), covariance(history))


def test_single_training_month_is_rejected():
    history = np.array([[0.01, 0.03], [0.02, 0.04]])
    with pytest.raises(ValueError, match="at least two training months"):
        rolling_backtest(history, window=1)
