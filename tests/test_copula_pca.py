import numpy as np
import pandas as pd
from scipy import stats

from var_models.copula import (cramer_von_mises_gof, fit_t_copula, pseudo_observations,
                               sample_t_copula)
from var_models.marginals import fit_best_marginal
from var_models.pca import pca_buckets


def test_t_copula_fit_recovers_correlation_and_heavy_tails():
    rho = np.array([[1.0, 0.6], [0.6, 1.0]])
    u = sample_t_copula(rho, 4.0, 3000, np.random.default_rng(0))
    rho_hat, df_hat = fit_t_copula(pseudo_observations(u))
    assert abs(rho_hat[0, 1] - 0.6) < 0.05
    assert df_hat <= 8


def test_cvm_does_not_reject_the_true_model():
    rho = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])
    u = pseudo_observations(sample_t_copula(rho, 5.0, 250, np.random.default_rng(1)))
    rho_hat, df_hat = fit_t_copula(u)
    assert cramer_von_mises_gof(u, rho_hat, df_hat, n_boot=100, seed=2)["p_value"] > 0.05


def test_marginal_fit_prefers_fat_tails_for_t_data_and_inverts():
    x = stats.t.rvs(3, scale=0.01, size=5000, random_state=3)
    m = fit_best_marginal(x)
    assert m.name in ("t", "laplace")
    assert np.isclose(m.ppf(np.array([0.5]))[0], np.median(x), atol=1e-3)


def test_pca_buckets_group_near_duplicates_only():
    rng = np.random.default_rng(4)
    base = rng.normal(size=500)
    changes = pd.DataFrame({
        "A": base + 0.05 * rng.normal(size=500),
        "A_twin": base + 0.05 * rng.normal(size=500),
        "B": rng.normal(size=500),
        "C": rng.normal(size=500),
    })
    buckets = pca_buckets(changes, max_distance=0.15)
    assert ["A", "A_twin"] in buckets
    assert ["B"] in buckets or ["C"] in buckets
