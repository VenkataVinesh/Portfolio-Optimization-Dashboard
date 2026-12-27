import numpy as np
import pytest

from backtest import covariance, net_returns, rolling_backtest, turnover
from optimization import max_sharpe


@pytest.mark.parametrize("shrinkage", [0.0, 0.5, 1.0])
def test_rolling_weights_and_aligned_returns(shrinkage):
    monthly = np.random.default_rng(7).normal(0.01, 0.04, (36, 4))
    weights, realised, equal = rolling_backtest(monthly, 24, shrinkage)
    assert weights.shape == (12, 4)
    assert ((weights >= 0) & (weights <= 1)).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    np.testing.assert_allclose(realised, [w @ row for w, row in zip(weights, monthly[24:])])
    np.testing.assert_allclose(equal, monthly[24:].mean(axis=1))


@pytest.mark.parametrize("shrinkage", [0.0, 0.5])
def test_fit_excludes_current_and_future_months(shrinkage):
    monthly = np.random.default_rng(8).normal(0.01, 0.04, (36, 4))
    weights, _, _ = rolling_backtest(monthly, 24, shrinkage)
    history = monthly[6:30]
    expected = max_sharpe(12 * history.mean(axis=0), 12 * covariance(history, shrinkage))
    np.testing.assert_allclose(weights[6], expected)
    monthly[30:, 0] += 0.5
    changed, _, _ = rolling_backtest(monthly, 24, shrinkage)
    np.testing.assert_allclose(changed[:7], weights[:7])


def test_shrinkage_preserves_variances_and_scales_covariances():
    history = np.random.default_rng(9).normal(size=(24, 4))
    sample = np.cov(history.T)
    np.testing.assert_allclose(covariance(history), sample)
    np.testing.assert_allclose(covariance(history, 0.5), (sample + np.diag(sample.diagonal())) / 2)
    with pytest.raises(ValueError):
        covariance(history, 1.1)


# Month 1 growth is (1.5, 1.0), so a 50/50 portfolio drifts to 60/40. Month 2 growth is (1.0, 1.2).
@pytest.mark.parametrize("weights, traded, net", [
    ([[0.5, 0.5], [0.5, 0.5]], [1.0, 0.2], [0.99 * 1.25 - 1, 0.998 * 1.1 - 1]),
    ([[0.5, 0.5], [0.6, 0.4]], [1.0, 0.0], [0.99 * 1.25 - 1, 0.08]),
    ([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0], [0.99 * 1.5 - 1, 0.98 * 1.2 - 1]),
], ids=["equal weight", "buy and hold", "full switch"])
def test_turnover_and_costs_match_hand_computed_values(weights, traded, net):
    prices = np.array([[100.0, 100.0], [150.0, 100.0], [150.0, 120.0]])
    asset_returns = prices[1:] / prices[:-1] - 1
    weights = np.array(weights)
    gross = (weights * asset_returns).sum(axis=1)
    amounts = turnover(weights, asset_returns)
    np.testing.assert_allclose(amounts, traded, atol=1e-12)
    np.testing.assert_allclose(net_returns(gross, amounts, 100), net)
    np.testing.assert_allclose(net_returns(gross, amounts, 0), gross)


@pytest.mark.parametrize("cost_bps", [-1, 5000])
def test_net_returns_rejects_invalid_cost(cost_bps):
    with pytest.raises(ValueError):
        net_returns(np.array([0.01]), np.array([1.0]), cost_bps)
