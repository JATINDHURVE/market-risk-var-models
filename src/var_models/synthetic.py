"""Synthetic market data and a small example portfolio.

The original project used licensed market data that cannot be published, so the
demo and tests run on simulated data with the features that matter for VaR:
correlated factors, fat tails (Student-t shocks) and volatility clustering (a
shared GARCH(1,1) variance process). Factor names are generic on purpose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .portfolio import Portfolio, Position

FACTORS = ["EQ_EU_A", "EQ_EU_B", "EQ_US_A", "EQ_US_B", "EURUSD", "EUR_2Y", "USD_5Y", "VOL_US_A"]
KINDS = {"EQ_EU_A": "log", "EQ_EU_B": "log", "EQ_US_A": "log", "EQ_US_B": "log",
         "EURUSD": "log", "EUR_2Y": "abs", "USD_5Y": "abs", "VOL_US_A": "log"}
START = {"EQ_EU_A": 100.0, "EQ_EU_B": 60.0, "EQ_US_A": 100.0, "EQ_US_B": 250.0,
         "EURUSD": 1.10, "EUR_2Y": 2.5, "USD_5Y": 4.0, "VOL_US_A": 0.25}
# Typical daily change size in calm markets (log change, or percentage points for rates).
DAILY_SCALE = np.array([0.012, 0.014, 0.013, 0.015, 0.004, 0.04, 0.05, 0.03])

# Correlation of the shocks: two equity regions, FX, rates, and a volatility factor
# that moves against its own stock (the leverage effect).
CORR = np.array([
    # EU_A  EU_B  US_A  US_B   FX   R_EU  R_US  VOL
    [1.00, 0.70, 0.45, 0.40, 0.10, 0.15, 0.10, -0.35],
    [0.70, 1.00, 0.40, 0.45, 0.10, 0.15, 0.10, -0.30],
    [0.45, 0.40, 1.00, 0.75, -0.05, 0.10, 0.20, -0.70],
    [0.40, 0.45, 0.75, 1.00, -0.05, 0.10, 0.20, -0.55],
    [0.10, 0.10, -0.05, -0.05, 1.00, 0.20, -0.20, 0.00],
    [0.15, 0.15, 0.10, 0.10, 0.20, 1.00, 0.55, -0.10],
    [0.10, 0.10, 0.20, 0.20, -0.20, 0.55, 1.00, -0.15],
    [-0.35, -0.30, -0.70, -0.55, 0.00, -0.10, -0.15, 1.00],
])


def simulate_market(n_days: int = 1250, seed: int = 0, df: float = 5.0,
                    garch: tuple[float, float, float] = (0.05, 0.08, 0.90)) -> pd.DataFrame:
    """Simulate daily factor levels on business days.

    Shocks are multivariate Student-t (``df`` degrees of freedom, unit variance) scaled
    by a common GARCH(1,1) volatility multiplier with parameters (omega, alpha, beta),
    normalised so the long-run multiplier is 1.
    """
    rng = np.random.default_rng(seed)
    omega, alpha, beta = garch
    long_run = omega / (1.0 - alpha - beta)
    chol = np.linalg.cholesky(CORR)

    var = long_run
    changes = np.empty((n_days, len(FACTORS)))
    for t in range(n_days):
        z = rng.standard_normal(len(FACTORS)) @ chol.T
        w = rng.chisquare(df) / df
        shock = z / np.sqrt(w) * np.sqrt((df - 2) / df)   # unit-variance t shock
        mult = np.sqrt(var / long_run)
        changes[t] = shock * DAILY_SCALE * mult
        # The variance process is driven by the first (broad equity) shock.
        var = omega + alpha * shock[0] ** 2 * long_run + beta * var

    levels = np.empty_like(changes)
    current = np.array([START[f] for f in FACTORS])
    for t in range(n_days):
        for j, f in enumerate(FACTORS):
            current[j] = current[j] * np.exp(changes[t, j]) if KINDS[f] == "log" else current[j] + changes[t, j]
        levels[t] = current
    index = pd.bdate_range("2018-01-01", periods=n_days)
    return pd.DataFrame(levels, index=index, columns=FACTORS)


def example_portfolio() -> Portfolio:
    """Long/short equities in two currencies, zero-coupon bonds and long options."""
    return Portfolio([
        Position("EU stock A long", "equity", 1_000, underlying="EQ_EU_A"),
        Position("EU stock B short", "equity", -800, underlying="EQ_EU_B"),
        Position("US stock A long", "equity", 600, fx="EURUSD", underlying="EQ_US_A"),
        Position("US stock B short", "equity", -150, fx="EURUSD", underlying="EQ_US_B"),
        Position("EUR 2Y zero long", "bond", 1_500, rate="EUR_2Y", maturity=2.0),
        Position("USD 5Y zero short", "bond", -700, fx="EURUSD", rate="USD_5Y", maturity=5.0),
        Position("US A call long", "option", 2_000, fx="EURUSD", underlying="EQ_US_A",
                 rate="USD_5Y", vol="VOL_US_A", strike=105.0, maturity=0.5, option_type="call"),
        Position("US A put long", "option", 2_000, fx="EURUSD", underlying="EQ_US_A",
                 rate="USD_5Y", vol="VOL_US_A", strike=90.0, maturity=0.25, option_type="put"),
    ])
