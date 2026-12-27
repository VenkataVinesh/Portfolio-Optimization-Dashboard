# Portfolio Optimization

Long-only Markowitz mean-variance optimisation, solved numerically with SciPy SLSQP. It computes the
max-Sharpe portfolio and the true efficient frontier. The data is **synthetic** (seeded), so the
output shows the method, not a market.

[![CI](https://github.com/VenkataVinesh/Portfolio-Optimization-Dashboard/actions/workflows/ci.yml/badge.svg)](https://github.com/VenkataVinesh/Portfolio-Optimization-Dashboard/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Efficient frontier, random long-only portfolios, single assets, max-Sharpe point and capital market line](efficient_frontier.png)

## Quick start

```bash
git clone https://github.com/VenkataVinesh/Portfolio-Optimization-Dashboard.git
cd Portfolio-Optimization-Dashboard
pip install -r requirements.txt
python optimization.py                                  # prints weights, writes efficient_frontier.png
pip install -r requirements-dev.txt && pytest -q
```

## How it works

- **Market** (`synthetic_market`): five assets, expected returns drawn from 5–20%. The covariance is a
  one-factor model, `B Bᵀ + D`, so it is positive-definite by construction.
- **Max Sharpe** (`max_sharpe`): minimise `−(wᵀμ − r_f) / √(wᵀΣw)` subject to `Σw = 1` and
  `0 ≤ w ≤ 1`, with r_f = 2%.
- **Efficient frontier** (`efficient_frontier`): for each target return, from the minimum-variance
  portfolio up to the best single asset, minimise `wᵀΣw` subject to `wᵀμ = target`, `Σw = 1`, `w ≥ 0`.
- The plot overlays 2,000 random long-only portfolios. None of them lie above or to the left of the
  frontier, and `tests/` checks exactly that.

## Results (synthetic data, `python optimization.py`)

| Asset | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| Max-Sharpe weight | 25.44% | 0.00% | 33.14% | 41.42% | 0.00% |

Expected return 16.55%, volatility 18.00%, Sharpe 0.809.

## Rolling backtest on synthetic data

Run `python backtest.py`. It draws 240 synthetic monthly returns per asset from the seeded
market. Each month, the optimiser estimates annualised means and covariance from the previous
60 months. It applies the weights to the next month only. Equal weighting rebalances on the
same dates. Both strategies use the same 180 test months.

The NumPy shrinkage option keeps each variance and scales off-diagonal covariances by
`1 - shrinkage`. The default is zero. The comparison also uses a fixed 50% shrinkage.

| Strategy | Annualised out-of-sample Sharpe (synthetic data) |
|---|---:|
| Equal weight | 0.771 |
| Max Sharpe with sample covariance | 0.947 |
| Max Sharpe with 50% shrinkage | 0.944 |

On this synthetic path, sample covariance gave the highest Sharpe. Both optimiser variants
beat equal weighting. The score uses annualised arithmetic mean return less the risk-free
rate, divided by annualised sample volatility. The table is before trading costs.

### Turnover and assumed trading costs

The same command prints mean monthly turnover for each strategy, then annualised return and
Sharpe net of a proportional cost. The default levels are 0, 10, 25 and 50 basis points of
traded value. These are assumptions, not measured costs. To set others:

```bash
python backtest.py --cost-bps 5 20 100
```

- Turnover is value bought plus value sold, as a fraction of the portfolio. Swapping the whole
  portfolio counts as 200%.
- Weights drift with asset returns during the month. Each trade is measured from the drifted
  weights, so equal weighting also pays to rebalance.
- The first month pays for the initial purchase from cash, a turnover of 100%. The printed mean
  turnover leaves it out, but the net returns include it. There is no final sale.
- Each month's net return is `(1 - cost × turnover) × (1 + return) - 1`.

## Limitations

- One seeded synthetic path cannot establish which strategy will perform better in a market.
- Covariance shrinkage leaves the estimated mean returns unchanged and subject to sampling error.
- Long-only, no turnover limits. The optimiser ignores trading costs when it picks weights.
- Costs are a flat assumed rate for every asset, with no market impact or fixed fees.
- Despite the repository name, this is a script, not a dashboard.

## Project layout

```
optimization.py     model, solvers, plot
backtest.py         rolling monthly comparison on synthetic returns
tests/              pytest: rolling fits, turnover and costs, shrinkage, PD covariance, constraints, optimality, frontier dominance
```

## License

MIT, see [LICENSE](LICENSE).
