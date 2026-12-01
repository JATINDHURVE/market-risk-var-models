"""Rolling, out-of-sample VaR forecasts for every method over a backtest period.

For each backtest day t the forecast uses only data up to day t-1, and is compared
with the realised P&L of the portfolio held from t-1 to t (positions and maturities
held fixed, as in the original project).

Expensive models are re-estimated only every few days, mirroring the original
set-up (copulas refitted once per 250 days, time-series models every 50 days on a
moving 500-day window). Between refits the copula model is reused as is, and the
time-series models filter each new day's data with their fixed parameters, so the
volatility forecast still updates daily.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .portfolio import Portfolio, factor_changes
from .var import CopulaModel, TimeSeriesVaR, delta_normal_var, historical_var, monte_carlo_var

METHODS = ("historical", "delta_normal", "monte_carlo_t_copula", "garch",
           "arma_garch", "arma_garch_evt")


def rolling_var(portfolio: Portfolio, levels: pd.DataFrame, kinds: Mapping[str, str],
                backtest_days: int, window: int = 250, ts_window: int = 500,
                alpha: float = 0.95, copula_refit: int = 250, ts_refit: int = 50,
                n_sims: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Return one row per backtest day: realised P&L and each method's VaR forecast."""
    rng = np.random.default_rng(seed)
    changes = factor_changes(levels, kinds)
    values = portfolio.value_history(levels)
    returns = np.log(values / values.shift(1)).iloc[1:]

    n = len(levels)
    start = n - backtest_days
    if start - 1 < max(window, ts_window):
        raise ValueError("not enough history before the backtest period")

    rows = []
    copula: CopulaModel | None = None
    ts_model: TimeSeriesVaR | None = None
    for k, t in enumerate(range(start, n)):
        today = levels.iloc[t - 1]                       # information set: up to t-1
        hist = changes.loc[: levels.index[t - 1]].iloc[-window:]
        value_today = float(values.iloc[t - 1])
        row = {"date": levels.index[t],
               "realised_pnl": float(values.iloc[t] - values.iloc[t - 1]),
               "historical": historical_var(portfolio, today, hist, kinds, alpha),
               "delta_normal": delta_normal_var(portfolio, today, hist, kinds, alpha)}

        if copula is None or k % copula_refit == 0:
            copula = CopulaModel.fit(hist)
        row["monte_carlo_t_copula"] = monte_carlo_var(portfolio, today, copula, kinds,
                                                      alpha, n_sims, rng)

        r = returns.loc[: levels.index[t - 1]].iloc[-ts_window:].to_numpy()
        if ts_model is None or k % ts_refit == 0:
            ts_model = TimeSeriesVaR.fit(r)
        row.update(ts_model.var(r, value_today, alpha))
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")
