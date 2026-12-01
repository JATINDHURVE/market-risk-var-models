"""Student-t copula: fitting, sampling and a Cramér-von Mises goodness-of-fit test.

A copula separates the *dependence* between risk factors from their individual
(marginal) distributions. The Monte Carlo VaR draws dependent uniforms from the
fitted t copula, then maps each uniform through its own fitted marginal.

Fitting follows the usual two-step route:

1. correlation matrix from Kendall's tau, rho_ij = sin(pi/2 * tau_ij), which is
   exact for elliptical copulas and needs no optimisation;
2. degrees of freedom by maximising the copula log-likelihood over a grid.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def pseudo_observations(x: np.ndarray) -> np.ndarray:
    """Column-wise ranks scaled into (0, 1): u = rank / (n + 1)."""
    x = np.asarray(x, dtype=float)
    return stats.rankdata(x, axis=0) / (x.shape[0] + 1.0)


def nearest_correlation(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clip negative eigenvalues and rescale to unit diagonal (simple PD repair)."""
    vals, vecs = np.linalg.eigh((mat + mat.T) / 2.0)
    fixed = vecs @ np.diag(np.maximum(vals, eps)) @ vecs.T
    d = np.sqrt(np.diag(fixed))
    return fixed / np.outer(d, d)


def kendall_correlation(u: np.ndarray) -> np.ndarray:
    """Copula correlation matrix from pairwise Kendall's tau."""
    k = u.shape[1]
    rho = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            tau = stats.kendalltau(u[:, i], u[:, j])[0]
            rho[i, j] = rho[j, i] = np.sin(np.pi / 2.0 * tau)
    return nearest_correlation(rho)


def t_copula_loglik(u: np.ndarray, rho: np.ndarray, df: float) -> float:
    """Log-likelihood of the t copula density at the pseudo-observations ``u``."""
    x = stats.t.ppf(u, df)
    joint = stats.multivariate_t(loc=np.zeros(rho.shape[0]), shape=rho, df=df).logpdf(x)
    margins = stats.t.logpdf(x, df).sum(axis=1)
    return float(np.sum(joint - margins))


def fit_t_copula(u: np.ndarray, df_grid: tuple[float, ...] = (3, 4, 5, 6, 8, 10, 15, 20, 30, 50)
                 ) -> tuple[np.ndarray, float]:
    """Fit a t copula to pseudo-observations. Returns (correlation matrix, degrees of freedom)."""
    rho = kendall_correlation(u)
    best_df = max(df_grid, key=lambda nu: t_copula_loglik(u, rho, nu))
    return rho, float(best_df)


def sample_t_copula(rho: np.ndarray, df: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n vectors of dependent uniforms from a t copula."""
    z = rng.standard_normal((n, rho.shape[0])) @ np.linalg.cholesky(rho).T
    w = rng.chisquare(df, size=(n, 1)) / df
    return stats.t.cdf(z / np.sqrt(w), df)


def _empirical_copula(sample: np.ndarray, points: np.ndarray) -> np.ndarray:
    """C_n(points): share of sample rows that are <= each point in every coordinate."""
    return np.array([np.mean(np.all(sample <= p, axis=1)) for p in points])


def cramer_von_mises_gof(u: np.ndarray, rho: np.ndarray, df: float, n_boot: int = 200,
                         n_ref: int = 5000, seed: int = 0) -> dict:
    """Parametric-bootstrap Cramér-von Mises test of the fitted t copula.

    Statistic: S = sum_i (C_emp(u_i) - C_model(u_i))^2, with C_model approximated by a
    large reference sample from the fitted copula. Its null distribution is built by
    replacing the data with samples of the same size drawn from the fitted copula.

    Simplification (documented): the bootstrap does not refit the copula on every
    replicate, so the test is approximate and somewhat conservative.
    """
    rng = np.random.default_rng(seed)
    reference = sample_t_copula(rho, df, n_ref, rng)
    stat = float(np.sum((_empirical_copula(u, u) - _empirical_copula(reference, u)) ** 2))
    null = np.empty(n_boot)
    for b in range(n_boot):
        sim = sample_t_copula(rho, df, u.shape[0], rng)
        null[b] = np.sum((_empirical_copula(sim, sim) - _empirical_copula(reference, sim)) ** 2)
    return {"statistic": stat, "p_value": float(np.mean(null >= stat)),
            "null_q95": float(np.quantile(null, 0.95))}
