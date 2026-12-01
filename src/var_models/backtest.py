"""VaR backtesting: exceedance counts and the standard coverage tests.

* Binomial acceptance interval: the band of exceedance counts that is consistent
  with the VaR level (this is the check the original course project used).
* Kupiec (1995) proportion-of-failures test: is the exceedance RATE right?
* Christoffersen (1998) independence test: do exceedances CLUSTER?
* Conditional coverage: Kupiec + independence together (chi-square, 2 d.o.f.).
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def exceedances(realised_pnl: np.ndarray, var: np.ndarray) -> np.ndarray:
    """True on days where the realised loss was larger than the VaR forecast."""
    return np.asarray(realised_pnl, dtype=float) < -np.asarray(var, dtype=float)


def binomial_acceptance_interval(n_days: int, p: float, confidence: float = 0.95
                                 ) -> tuple[int, int]:
    """Two-sided interval of exceedance counts accepted at the given confidence."""
    lo = stats.binom.ppf((1 - confidence) / 2, n_days, p)
    hi = stats.binom.ppf(1 - (1 - confidence) / 2, n_days, p)
    return int(lo), int(hi)


def _xlogy(x: float, y: float) -> float:
    """x * log(y) with the convention 0 * log(0) = 0."""
    return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(hits: np.ndarray, p: float) -> dict:
    """Kupiec likelihood-ratio test that the exceedance probability equals p."""
    hits = np.asarray(hits, dtype=bool)
    n, x = hits.size, int(hits.sum())
    phat = x / n
    lr = -2 * (_xlogy(n - x, 1 - p) + _xlogy(x, p) - _xlogy(n - x, 1 - phat) - _xlogy(x, phat))
    return {"exceedances": x, "expected": n * p, "lr": float(lr),
            "p_value": float(stats.chi2.sf(lr, 1))}


def christoffersen_independence(hits: np.ndarray) -> dict:
    """Markov-chain test that an exceedance today does not change tomorrow's probability."""
    h = np.asarray(hits, dtype=int)
    prev, curr = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_null = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll_alt = (_xlogy(n00, 1 - pi0) + _xlogy(n01, pi0) + _xlogy(n10, 1 - pi1) + _xlogy(n11, pi1))
    lr = -2 * (ll_null - ll_alt)
    return {"n11": n11, "lr": float(lr), "p_value": float(stats.chi2.sf(lr, 1))}


def conditional_coverage(hits: np.ndarray, p: float) -> dict:
    """Christoffersen conditional coverage: LR_pof + LR_ind ~ chi-square(2)."""
    lr = kupiec_pof(hits, p)["lr"] + christoffersen_independence(hits)["lr"]
    return {"lr": float(lr), "p_value": float(stats.chi2.sf(lr, 2))}


def backtest_summary(realised_pnl: np.ndarray, var: np.ndarray, alpha: float = 0.95) -> dict:
    """All checks in one dictionary for one VaR series."""
    hits = exceedances(realised_pnl, var)
    p = 1 - alpha
    lo, hi = binomial_acceptance_interval(hits.size, p)
    pof = kupiec_pof(hits, p)
    return {
        "days": int(hits.size),
        "exceedances": pof["exceedances"],
        "accept_low": lo,
        "accept_high": hi,
        "inside_band": lo <= pof["exceedances"] <= hi,
        "kupiec_p": pof["p_value"],
        "independence_p": christoffersen_independence(hits)["p_value"],
        "cond_coverage_p": conditional_coverage(hits, p)["p_value"],
    }
