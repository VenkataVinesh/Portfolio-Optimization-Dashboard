"""Rolling monthly comparison on seeded synthetic returns."""
from __future__ import annotations

import numpy as np

from optimization import RISK_FREE, OptimizationError, max_sharpe, synthetic_market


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


def main() -> None:
    mu, cov = synthetic_market()
    monthly = np.random.default_rng(42).multivariate_normal(mu / 12, cov / 12, size=240)
    _, sample, equal = rolling_backtest(monthly)
    _, shrunk, _ = rolling_backtest(monthly, shrinkage=0.5)
    print("Out-of-sample annualised Sharpe (synthetic monthly returns)")
    for name, returns in [("Equal weight", equal), ("Max Sharpe", sample),
                          ("Max Sharpe with 50% shrinkage", shrunk)]:
        print(f"  {name}: {annual_sharpe(returns):.3f}")


if __name__ == "__main__":
    try:
        main()
    except OptimizationError as exc:
        raise SystemExit(str(exc)) from None
