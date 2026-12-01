"""Choose a marginal distribution for each risk factor by AIC.

The original project fitted a list of scipy distributions to every risk factor in
every yearly window and kept the one with the lowest AIC. The same idea here, with a
shorter list of distributions that make sense for daily changes (two-sided support).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

CANDIDATES = {
    "norm": stats.norm,
    "t": stats.t,
    "logistic": stats.logistic,
    "laplace": stats.laplace,
    "genlogistic": stats.genlogistic,
}


@dataclass(frozen=True)
class Marginal:
    """A fitted scipy distribution with its parameters and AIC."""

    name: str
    params: tuple[float, ...]
    aic: float

    @property
    def dist(self) -> stats.rv_continuous:
        return CANDIDATES[self.name]

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Inverse CDF: maps copula uniforms back to risk-factor changes."""
        return self.dist.ppf(u, *self.params)


def fit_best_marginal(x: np.ndarray, candidates: tuple[str, ...] = tuple(CANDIDATES)) -> Marginal:
    """Fit each candidate by maximum likelihood and return the lowest-AIC one."""
    x = np.asarray(x, dtype=float)
    best: Marginal | None = None
    for name in candidates:
        dist = CANDIDATES[name]
        with np.errstate(all="ignore"):
            params = dist.fit(x)
            loglik = float(np.sum(dist.logpdf(x, *params)))
        if not np.isfinite(loglik):
            continue
        aic = 2 * len(params) - 2 * loglik
        if best is None or aic < best.aic:
            best = Marginal(name, tuple(float(p) for p in params), aic)
    if best is None:
        raise ValueError("no candidate distribution could be fitted")
    return best
