import numpy as np
import pytest

from backtest import rolling_backtest


WINDOW = 24
SPLIT = 29  # Last observed month, indexed from zero.
# The weights for the next month are set at the close of SPLIT.
SPLIT_WEIGHT = SPLIT + 1 - WINDOW


@pytest.fixture
def simulated_returns():
    return np.random.default_rng(42).normal(0.01, 0.04, (36, 4))


def test_future_returns_leave_weights_unchanged(simulated_returns):
    weights, _, _ = rolling_backtest(simulated_returns, WINDOW)
    changed = simulated_returns.copy()
    changed[SPLIT + 1:] = [0.35, -0.25, 0.20, -0.30]
    refit, _, _ = rolling_backtest(changed, WINDOW)

    through_split = slice(None, SPLIT_WEIGHT + 1)
    np.testing.assert_allclose(
        refit[through_split], weights[through_split], rtol=0, atol=1e-10
    )


def test_estimation_returns_affect_weights(simulated_returns):
    weights, _, _ = rolling_backtest(simulated_returns, WINDOW)
    changed = simulated_returns.copy()
    changed[SPLIT + 1 - WINDOW:SPLIT + 1, 0] += 0.05
    refit, _, _ = rolling_backtest(changed, WINDOW)

    assert not np.allclose(refit[SPLIT_WEIGHT], weights[SPLIT_WEIGHT], rtol=0, atol=1e-6)
