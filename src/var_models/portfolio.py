"""Risk factors, positions and full revaluation of a multi-currency portfolio.

A risk factor is one column of a price/level table: an equity price, an FX rate,
a zero yield (in percent) or an implied volatility. Each factor has a *kind* that
decides how a daily change is measured:

* ``"log"``  for prices, FX rates and volatilities: change = ln(x_t / x_{t-1})
* ``"abs"``  for interest rates:                    change = x_t - x_{t-1}

Additive changes for rates follow the original project (rates can be near zero or
negative, so log changes are not meaningful).

The base currency is EUR. An FX factor such as ``EURUSD`` is quoted as units of the
foreign currency per 1 EUR, so a USD value is converted with ``value / EURUSD``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .pricing import black_scholes, bond_price

Levels = Mapping[str, np.ndarray | float]


@dataclass(frozen=True)
class Position:
    """One holding. ``quantity`` is in units (shares, 100-face bonds, options); negative = short."""

    name: str
    kind: str                       # "equity", "bond" or "option"
    quantity: float
    fx: str | None = None           # FX factor for non-EUR positions, None for EUR
    underlying: str | None = None   # equity factor (equity and option positions)
    rate: str | None = None         # yield factor (bond and option positions)
    vol: str | None = None          # volatility factor (option positions)
    strike: float = 0.0
    maturity: float = 0.0           # years (bond and option positions)
    coupon_pct: float = 0.0
    option_type: str = "call"

    def value(self, levels: Levels) -> np.ndarray:
        """Value of the position in EUR for the given factor levels."""
        if self.kind == "equity":
            local = np.asarray(levels[self.underlying], dtype=float)
        elif self.kind == "bond":
            local = bond_price(self.maturity, levels[self.rate], self.coupon_pct)
        elif self.kind == "option":
            local = black_scholes(levels[self.underlying], self.strike, levels[self.rate],
                                  levels[self.vol], self.maturity, self.option_type)
        else:
            raise ValueError(f"unknown position kind {self.kind!r}")
        fx = 1.0 if self.fx is None else np.asarray(levels[self.fx], dtype=float)
        return self.quantity * local / fx


@dataclass
class Portfolio:
    """A list of positions valued together. Maturities are held constant over time."""

    positions: list[Position]

    def value(self, levels: Levels) -> np.ndarray:
        """Total EUR value. Works on scalars or on arrays of scenarios."""
        return sum(p.value(levels) for p in self.positions)

    def value_history(self, history: pd.DataFrame) -> pd.Series:
        """Portfolio value on every row of a factor-level table (one row = one day)."""
        cols = {c: history[c].to_numpy() for c in history.columns}
        return pd.Series(self.value(cols), index=history.index, name="portfolio_value")


def factor_changes(history: pd.DataFrame, kinds: Mapping[str, str]) -> pd.DataFrame:
    """Daily risk-factor changes: log changes or absolute changes depending on kind."""
    out = {}
    for col in history.columns:
        x = history[col]
        out[col] = np.log(x / x.shift(1)) if kinds[col] == "log" else x.diff()
    return pd.DataFrame(out, index=history.index).iloc[1:]


def apply_changes(today: pd.Series, changes: np.ndarray, columns: list[str],
                  kinds: Mapping[str, str]) -> dict[str, np.ndarray]:
    """Shock today's levels with a matrix of changes (one row per scenario).

    Returns a dict factor -> array of scenario levels, ready for ``Portfolio.value``.
    """
    changes = np.atleast_2d(changes)
    shocked = {}
    for j, col in enumerate(columns):
        base = float(today[col])
        shocked[col] = base * np.exp(changes[:, j]) if kinds[col] == "log" else base + changes[:, j]
    return shocked


def scenario_pnl(portfolio: Portfolio, today: pd.Series, changes: np.ndarray,
                 columns: list[str], kinds: Mapping[str, str]) -> np.ndarray:
    """P&L of the portfolio under each scenario, by full revaluation."""
    base_value = portfolio.value({c: float(today[c]) for c in columns})
    return portfolio.value(apply_changes(today, changes, columns, kinds)) - base_value
