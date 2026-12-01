"""Multi-method one-day Value at Risk with backtesting.

Modules
-------
pricing    bond and Black-Scholes pricing (vectorised, for full revaluation)
portfolio  risk factors, positions, scenario P&L
synthetic  simulated market data and an example multi-currency portfolio
marginals  AIC choice of a marginal distribution per risk factor
copula     Student-t copula fit, sampling, Cramér-von Mises goodness of fit
pca        PCA-based risk-factor bucketing
var        historical, delta-normal, Monte Carlo t-copula, GARCH, ARMA-GARCH(-EVT)
backtest   binomial acceptance band, Kupiec, Christoffersen tests
rolling    out-of-sample VaR forecasts for every method over a backtest period
"""

__version__ = "1.0.0"
