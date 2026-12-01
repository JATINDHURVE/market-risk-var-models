<div align="center">

# Market Risk: Multi-Method Value at Risk

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.15-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![statsmodels](https://img.shields.io/badge/statsmodels-0.14-4B6C8C)](https://www.statsmodels.org/)
[![arch](https://img.shields.io/badge/arch-7.x-0F766E)](https://arch.readthedocs.io/)
[![tests](https://img.shields.io/badge/tests-19%20passing-2EA44F?logo=pytest&logoColor=white)](tests/)
[![status](https://img.shields.io/badge/status-complete-147D64)]()
[![license](https://img.shields.io/badge/license-MIT-64748B)](LICENSE)

</div>

One-day Value at Risk (VaR) for a multi-currency portfolio of stocks, zero-coupon
bonds and options, estimated six ways and backtested out of sample:

| Method | Idea |
|---|---|
| Historical simulation | Revalue today's portfolio under the last 250 observed days of risk-factor changes |
| Delta-normal | Linearise the portfolio (finite-difference deltas) and assume normal changes |
| Monte Carlo with a Student-t copula | Fitted marginal per risk factor (chosen by AIC) + t copula for the dependence, full revaluation |
| GARCH | GARCH(1,1) with Student-t shocks on portfolio returns |
| ARMA-GARCH | ARMA mean (order by AIC) + GARCH(1,1)-t volatility |
| ARMA-GARCH-EVT | Same, with the residual tail from a generalised Pareto (peaks-over-threshold) fit |

Each forecast is checked against the realised P&L with a binomial acceptance band,
the Kupiec proportion-of-failures test and the Christoffersen independence and
conditional-coverage tests.

![VaR backtest on synthetic data](docs/var_backtest.png)

## Why I built it

This started as a group project in the Market Risk Modelling course of my MSc at
Frankfurt School (group project, spring 2024). The course version lived in one long
notebook tied to a licensed data set. I rewrote the method as a small, tested Python
package that runs on synthetic data, so the approach can be read, run and checked
by anyone, and pointed at free real data with one script.

## Method

1. **Risk factors.** Equity prices, FX rates, zero yields and implied volatilities.
   Prices, FX and volatilities move by log changes; interest rates by absolute changes
   (rates can be near zero), as in the original project.
2. **Full revaluation.** Every scenario re-prices every position: bonds with continuous
   discounting, options with Black-Scholes, foreign positions converted to EUR.
3. **Monte Carlo with a t copula.** For each risk factor the best of five candidate
   distributions is chosen by AIC. The dependence is a Student-t copula: correlation
   from Kendall's tau (rho = sin(pi/2 * tau)), degrees of freedom by maximum likelihood
   over a grid. A Cramér-von Mises test (parametric bootstrap) checks the fit. The
   copula is refitted every 250 days, as in the original (yearly updates).
4. **PCA bucketing.** Factors whose loadings on the first two principal components
   nearly coincide can share one simulated driver. The original project used this
   plus economic judgement to cut 55 risk factors to 41.
5. **Time-series models** run on the portfolio's own log returns over a moving
   500-day window, re-estimated every 50 days and filtered forward daily with fixed
   parameters in between.
6. **Backtesting.** Exceedance = realised loss larger than the VaR forecast made the
   day before. The acceptance band is the central 95% of a Binomial(n, 1 - alpha).

## Results

### From the original course project (licensed data, 3 Aug 2017 to 12 Apr 2024)

The group's portfolio: a long book of about USD 1.78m (54% bonds, 45% equities, 1%
options) and a short book of about USD 0.86m, across USD, EUR, AUD, GBP, CHF, JPY,
CNY and KRW, with 55 risk factors (41 after bucketing). Value on 12 Apr 2024:
**EUR 917,320**. All VaR figures are one-day **95%** VaR.

| Method | Backtest days | Acceptance band | Exceedances | Verdict |
|---|---|---|---|---|
| Historical simulation | 1,500 | 59-92 | 92 | inside, at the upper edge |
| Delta-normal | 1,500 | 59-92 | 50 | below the band: too conservative |
| Monte Carlo, t copula | 1,500 | 59-92 | 91 | inside |
| ARMA-GARCH | 1,250 | 48-78 | 198 | far above: too aggressive |
| ARMA-GARCH-EVT | 1,250 | 48-78 | 98 | above, but a large improvement on ARMA-GARCH |

* Historical-simulation VaR on 12 Apr 2024: EUR 8,195 (bootstrap 95% interval
  EUR 6,738 to 9,502). Delta-normal on the same day: EUR 9,539.
* The Cramér-von Mises test did not reject the fitted t copula at any refit date checked.
* A plain GARCH model on portfolio returns was tried and dropped: it overstated
  realised losses by far.
* The time-series models start 250 days later because they need a 500-day window.

### From this repository's demo (synthetic data, so only a sanity check)

`python demo.py` simulates 1,250 days and backtests the last 500. On that synthetic
sample all six methods fall inside the 16-35 acceptance band; the delta-normal VaR is
again the most conservative (19 exceedances, highest average VaR). Synthetic data has
no regime breaks, so this is a check that the code works, not evidence about the models.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -q        # 19 tests, offline, ~10 s
python demo.py             # offline, ~25 s on a laptop, writes docs/var_backtest.png
```

Use the package in your own code:

```python
import sys; sys.path.insert(0, "src")       # or: pip install -e .
from var_models import synthetic
from var_models.rolling import rolling_var

levels = synthetic.simulate_market(1250, seed=1)
res = rolling_var(synthetic.example_portfolio(), levels, synthetic.KINDS, backtest_days=250)
```

## Data

No market data is included. The original project used licensed data provided through
the university, which I cannot redistribute, so:

* the demo and tests use `src/var_models/synthetic.py` (correlated Student-t shocks
  with GARCH-style volatility clustering);
* `scripts/download_market_data.py` builds a comparable real table from free
  sources (Yahoo Finance prices and FX, FRED Treasury yields, a realised-volatility
  proxy for implied volatility). It needs internet and `pip install yfinance`.

## Repository structure

```
src/var_models/
  pricing.py     bond and Black-Scholes pricing (vectorised)
  portfolio.py   risk factors, positions, full-revaluation scenario P&L
  synthetic.py   simulated market data and an example portfolio
  marginals.py   AIC choice of a marginal distribution per factor
  copula.py      t copula fit, sampling, Cramér-von Mises test
  pca.py         PCA risk-factor bucketing
  var.py         the VaR methods
  backtest.py    acceptance band, Kupiec, Christoffersen
  rolling.py     out-of-sample VaR forecasts over a backtest period
tests/           pricing, VaR, backtest, copula / PCA tests
scripts/         optional real-data download
demo.py          end-to-end run on synthetic data
docs/            chart produced by the demo
```

## Limitations

* Positions and maturities are held fixed through the backtest (no ageing, no
  dividends, no liquidity effects), as in the original.
* The Cramér-von Mises bootstrap does not refit the copula on each replicate, so the
  test is approximate.
* The time-series methods model the portfolio's return series as a whole, so they
  ignore its changing composition of risks; that is one reason they performed worst
  on the real data.
* The free-data script replaces implied volatility by realised volatility and uses
  US yields for both curves; it is a convenience, not a reproduction of the course data.
* This repository is a clean re-implementation in Python, not the original notebook.
  The original used R (rugarch, qrmtools) for the ARMA-GARCH-EVT part; here it is done
  with `statsmodels`, `arch` and `scipy`, so numbers on the same data would differ slightly.

## Credits

Group project, Market Risk Modelling, Frankfurt School of Finance & Management, spring 2024.
The results quoted above come from that joint group work. This Python package is my own
re-implementation of the method for this repository.

## License

MIT, see [LICENSE](LICENSE).
