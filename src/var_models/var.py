"""Five ways to estimate one-day Value at Risk.

Sign convention: VaR is reported as a POSITIVE number of euros, the loss that is
exceeded with probability ``1 - alpha``. ``alpha=0.95`` (the level used in the
original project) means the 5% worst day.

Methods
-------
1. Historical simulation   : revalue today's portfolio under the last N observed
                             risk-factor changes; take the empirical quantile.
2. Delta-normal            : linearise the portfolio around today (finite-difference
                             deltas), assume normal factor changes.
3. Monte Carlo + t copula  : fit a marginal per factor and a t copula for the
                             dependence; simulate changes; full revaluation.
4. GARCH                   : GARCH(1,1) with Student-t shocks on portfolio returns.
5. ARMA-GARCH(-EVT)        : ARMA mean + GARCH(1,1) volatility on portfolio returns;
                             the quantile of the standardised residuals comes either
                             from the fitted t distribution or from an extreme-value
                             (peaks-over-threshold, generalised Pareto) tail fit.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA

from .copula import fit_t_copula, pseudo_observations, sample_t_copula
from .marginals import Marginal, fit_best_marginal
from .portfolio import Portfolio, scenario_pnl


def quantile_var(pnl: np.ndarray, alpha: float = 0.95) -> float:
    """VaR from a sample of P&L outcomes: minus the (1 - alpha) quantile."""
    return float(-np.quantile(np.asarray(pnl, dtype=float), 1.0 - alpha))


# 1. Historical simulation ------------------------------------------------------------

def historical_var(portfolio: Portfolio, today: pd.Series, changes: pd.DataFrame,
                   kinds: Mapping[str, str], alpha: float = 0.95) -> float:
    """Full-revaluation historical-simulation VaR over the rows of ``changes``."""
    pnl = scenario_pnl(portfolio, today, changes.to_numpy(), list(changes.columns), kinds)
    return quantile_var(pnl, alpha)


# 2. Delta-normal ---------------------------------------------------------------------

def deltas(portfolio: Portfolio, today: pd.Series, columns: list[str],
           kinds: Mapping[str, str], bump: float = 1e-4) -> np.ndarray:
    """dP/dx for each factor change x (central finite differences)."""
    shocks = np.vstack([np.eye(len(columns)) * bump, -np.eye(len(columns)) * bump])
    pnl = scenario_pnl(portfolio, today, shocks, columns, kinds)
    k = len(columns)
    return (pnl[:k] - pnl[k:]) / (2 * bump)


def delta_normal_var(portfolio: Portfolio, today: pd.Series, changes: pd.DataFrame,
                     kinds: Mapping[str, str], alpha: float = 0.95) -> float:
    """VaR = z_alpha * sqrt(d' S d) - d' m, with S, m the covariance and mean of changes."""
    d = deltas(portfolio, today, list(changes.columns), kinds)
    mean = changes.mean().to_numpy() @ d
    sd = float(np.sqrt(d @ changes.cov().to_numpy() @ d))
    return float(stats.norm.ppf(alpha) * sd - mean)


# 3. Monte Carlo with a t copula -------------------------------------------------------

@dataclass
class CopulaModel:
    """Fitted marginals + t copula for a set of risk factors."""

    columns: list[str]
    marginals: list[Marginal]
    rho: np.ndarray
    df: float

    @classmethod
    def fit(cls, changes: pd.DataFrame) -> "CopulaModel":
        x = changes.to_numpy()
        marginals = [fit_best_marginal(x[:, j]) for j in range(x.shape[1])]
        rho, df = fit_t_copula(pseudo_observations(x))
        return cls(list(changes.columns), marginals, rho, df)

    def simulate(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Simulated risk-factor changes, one row per scenario."""
        u = np.clip(sample_t_copula(self.rho, self.df, n, rng), 1e-6, 1 - 1e-6)
        return np.column_stack([m.ppf(u[:, j]) for j, m in enumerate(self.marginals)])


def monte_carlo_var(portfolio: Portfolio, today: pd.Series, model: CopulaModel,
                    kinds: Mapping[str, str], alpha: float = 0.95, n_sims: int = 5000,
                    rng: np.random.Generator | None = None) -> float:
    """Full-revaluation Monte Carlo VaR from a fitted copula model."""
    rng = rng or np.random.default_rng()
    sims = model.simulate(n_sims, rng)
    return quantile_var(scenario_pnl(portfolio, today, sims, model.columns, kinds), alpha)


# 4-5. Time-series models on portfolio returns ---------------------------------------

def _gpd_quantile(losses: np.ndarray, alpha: float, threshold_q: float = 0.90) -> float:
    """Peaks-over-threshold quantile of ``losses`` at level alpha (McNeil-Frey style).

    VaR = u + (beta/xi) * (((1 - alpha) / (N_u / N)) ** (-xi) - 1)
    """
    u = float(np.quantile(losses, threshold_q))
    excess = losses[losses > u] - u
    xi, _, beta = stats.genpareto.fit(excess, floc=0.0)
    tail_share = excess.size / losses.size
    if abs(xi) < 1e-6:  # exponential limit
        return u + beta * np.log(tail_share / (1.0 - alpha))
    return u + beta / xi * (((1.0 - alpha) / tail_share) ** (-xi) - 1.0)


def _unit_t_quantile(prob: float, nu: float) -> float:
    """Quantile of a Student-t rescaled to unit variance (the arch 't' convention)."""
    return float(stats.t.ppf(prob, nu) * np.sqrt((nu - 2) / nu))


def select_arma(returns: np.ndarray, max_order: int = 2):
    """Pick ARMA(p, q), p, q <= max_order, by AIC. Returns the fitted statsmodels result."""
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in range(max_order + 1):
            for q in range(max_order + 1):
                try:
                    res = ARIMA(returns, order=(p, 0, q), trend="c").fit()
                except Exception:  # noqa: BLE001 - a failed candidate is simply skipped
                    continue
                if best is None or res.aic < best.aic:
                    best = res
    return best


@dataclass
class TimeSeriesVaR:
    """GARCH, ARMA-GARCH and ARMA-GARCH-EVT VaR on portfolio log returns.

    ``fit`` estimates parameters on a window of returns. ``var`` then filters any later
    window forward with those FIXED parameters, so the volatility forecast updates
    every day while the (slow) estimation runs only on refit days.
    """

    garch_params: pd.Series
    arma: object                 # statsmodels ARIMAResults with the chosen order
    arma_garch_params: pd.Series

    @classmethod
    def fit(cls, returns: np.ndarray, max_order: int = 2) -> "TimeSeriesVaR":
        r = 100 * np.asarray(returns, dtype=float)
        garch = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        arma = select_arma(r, max_order)
        resid = np.asarray(arma.resid)
        ag = arch_model(resid, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        return cls(garch.params, arma, ag.params)

    def var(self, returns: np.ndarray, value_today: float, alpha: float = 0.95) -> dict:
        """One-day VaR in euros for all three variants, using data up to today."""
        r = 100 * np.asarray(returns, dtype=float)
        out = {}

        g = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fix(self.garch_params)
        f = g.forecast(horizon=1, reindex=False)
        mu, sigma = float(f.mean.iloc[-1, 0]), float(np.sqrt(f.variance.iloc[-1, 0]))
        q = _unit_t_quantile(1 - alpha, float(self.garch_params["nu"]))
        out["garch"] = -(mu + sigma * q) / 100 * value_today

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arma = self.arma.apply(r, refit=False)
        mu = float(np.asarray(arma.forecast(1))[0])
        resid = np.asarray(arma.resid)
        ag = arch_model(resid, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fix(self.arma_garch_params)
        sigma = float(np.sqrt(ag.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]))
        q_t = _unit_t_quantile(1 - alpha, float(self.arma_garch_params["nu"]))
        out["arma_garch"] = -(mu + sigma * q_t) / 100 * value_today

        z = np.asarray(ag.std_resid)
        z = z[np.isfinite(z)]
        q_evt = -_gpd_quantile(-z, alpha)
        out["arma_garch_evt"] = -(mu + sigma * q_evt) / 100 * value_today
        return out


def garch_var(returns: np.ndarray, value_today: float, alpha: float = 0.95) -> float:
    """GARCH(1,1)-t VaR in euros, estimated and forecast on the same window."""
    return TimeSeriesVaR.fit(returns).var(returns, value_today, alpha)["garch"]


def arma_garch_var(returns: np.ndarray, value_today: float, alpha: float = 0.95,
                   evt: bool = False) -> float:
    """ARMA-GARCH(1,1) VaR in euros; ``evt=True`` uses a GPD tail for the residual quantile."""
    out = TimeSeriesVaR.fit(returns).var(returns, value_today, alpha)
    return out["arma_garch_evt" if evt else "arma_garch"]
