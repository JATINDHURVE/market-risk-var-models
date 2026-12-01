"""Pricing functions used for full revaluation of the portfolio.

All functions are vectorised: every argument may be a NumPy array, so one call can
price a position under thousands of simulated scenarios at once.

Conventions
-----------
* Yields and interest rates are quoted in percent (3.5 means 3.5%).
* Discounting is continuous, as in the original course project.
* Volatility is annualised, as a decimal (0.25 means 25%).
* Time is in years.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm


def bond_price(maturity: float, yield_pct: ArrayLike, coupon_pct: float = 0.0,
               payments_per_year: int = 1) -> np.ndarray:
    """Price per 100 face value of a fixed-coupon bond with continuous discounting.

    A zero-coupon bond is the special case ``coupon_pct=0``.

    Parameters
    ----------
    maturity : years to maturity (coupon dates are assumed to fall on whole periods).
    yield_pct : continuously compounded yield in percent.
    coupon_pct : annual coupon in percent of face value.
    payments_per_year : 1 for annual, 2 for semi-annual coupons.
    """
    y = np.asarray(yield_pct, dtype=float) / 100.0
    n_payments = int(round(maturity * payments_per_year))
    times = np.arange(1, n_payments + 1) / payments_per_year
    coupon = coupon_pct / payments_per_year
    # Sum over coupon dates; y[..., None] broadcasts scenarios against payment times.
    coupons = coupon * np.exp(-y[..., None] * times).sum(axis=-1) if n_payments else 0.0
    return coupons + 100.0 * np.exp(-y * maturity)


def black_scholes(spot: ArrayLike, strike: float, rate_pct: ArrayLike, vol: ArrayLike,
                  maturity: float, kind: str = "call") -> np.ndarray:
    """Black-Scholes price of a European option on a non-dividend-paying stock."""
    s = np.asarray(spot, dtype=float)
    r = np.asarray(rate_pct, dtype=float) / 100.0
    sigma = np.maximum(np.asarray(vol, dtype=float), 1e-8)
    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(s / strike) + (r + 0.5 * sigma**2) * maturity) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    discount = np.exp(-r * maturity)
    if kind == "call":
        return s * norm.cdf(d1) - strike * discount * norm.cdf(d2)
    if kind == "put":
        return strike * discount * norm.cdf(-d2) - s * norm.cdf(-d1)
    raise ValueError("kind must be 'call' or 'put'")
