"""Rolling monthly comparison on seeded synthetic returns."""
from __future__ import annotations

import argparse

import numpy as np

from optimization import RISK_FREE, max_sharpe, synthetic_market

ASSUMED_COSTS_BPS = [0.0, 10.0, 25.0, 50.0]


def covariance(history: np.ndarray, shrinkage: float = 0.0) -> np.ndarray:
    """Shrink sample covariance toward its diagonal, preserving asset variances."""
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must be between zero and one")
    sample = np.atleast_2d(np.cov(history, rowvar=False))
    return (1 - shrinkage) * sample + shrinkage * np.diag(np.diag(sample))


def rolling_backtest(
    monthly: np.ndarray, window: int = 60, shrinkage: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return fitted weights, realised returns and equal-weight returns from month window onward."""
    if monthly.ndim != 2 or not monthly.shape[1] or not 2 <= window < len(monthly):
        raise ValueError("need assets, at least two training months and a test month")
    weights = []
    for t in range(window, len(monthly)):
        history = monthly[t - window:t]
        weights.append(max_sharpe(12 * history.mean(axis=0), 12 * covariance(history, shrinkage)))
    weights = np.array(weights)
    test = monthly[window:]
    return weights, (weights * test).sum(axis=1), test.mean(axis=1)


def annual_sharpe(returns: np.ndarray) -> float:
    return (12 * returns.mean() - RISK_FREE) / (np.sqrt(12) * returns.std(ddof=1))


def turnover(weights: np.ndarray, asset_returns: np.ndarray) -> np.ndarray:
    """Return value bought plus value sold at each rebalance, as a fraction of the portfolio.

    The first entry is the initial purchase from cash. Later entries compare the new target
    with the previous weights after they drifted with that month's asset returns.
    """
    grown = weights * (1 + asset_returns)
    drifted = grown / grown.sum(axis=1, keepdims=True)
    held = np.vstack([np.zeros(weights.shape[1]), drifted[:-1]])
    return np.abs(weights - held).sum(axis=1)


def net_returns(returns: np.ndarray, traded: np.ndarray, cost_bps: float) -> np.ndarray:
    """Charge a proportional cost on traded value before each month's return is earned."""
    if not 0 <= cost_bps < 5000:
        raise ValueError("cost must be at least zero and below 5000 basis points")
    return (1 - cost_bps / 10_000 * traded) * (1 + returns) - 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-bps", type=float, nargs="+", default=ASSUMED_COSTS_BPS,
                        help="assumed cost levels, in basis points of traded value")
    costs = parser.parse_args().cost_bps
    if any(not 0 <= cost < 5000 for cost in costs):
        parser.error("each cost must be at least zero and below 5000 basis points")

    mu, cov = synthetic_market()
    window = 60
    monthly = np.random.default_rng(42).multivariate_normal(mu / 12, cov / 12, size=240)
    sample_weights, sample, equal = rolling_backtest(monthly, window)
    shrunk_weights, shrunk, _ = rolling_backtest(monthly, window, shrinkage=0.5)
    equal_weights = np.full_like(sample_weights, 1 / monthly.shape[1])
    strategies = [("Equal weight", equal_weights, equal), ("Max Sharpe", sample_weights, sample),
                  ("Max Sharpe with 50% shrinkage", shrunk_weights, shrunk)]
    print("Out-of-sample annualised Sharpe (synthetic monthly returns)")
    for name, _, returns in strategies:
        print(f"  {name}: {annual_sharpe(returns):.3f}")

    traded = {name: turnover(weights, monthly[window:]) for name, weights, _ in strategies}
    print("\nMean turnover per monthly rebalance, bought plus sold, excluding the initial purchase")
    for name, amounts in traded.items():
        print(f"  {name}: {amounts[1:].mean():.2%}")

    print("\nNet of costs (cost levels are assumptions, not measured; initial purchase included)")
    for cost in costs:
        print(f"  Assumed cost {cost:g} bps of traded value")
        for name, _, returns in strategies:
            net = net_returns(returns, traded[name], cost)
            print(f"    {name}: annualised return {12 * net.mean():.2%}, Sharpe {annual_sharpe(net):.3f}")


if __name__ == "__main__":
    main()
