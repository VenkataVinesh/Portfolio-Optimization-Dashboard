import numpy as np
import pytest

from backtest import covariance, rolling_backtest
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
