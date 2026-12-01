import numpy as np

from var_models.backtest import (binomial_acceptance_interval, christoffersen_independence,
                                 conditional_coverage, exceedances, kupiec_pof)


def test_acceptance_interval_matches_original_project():
    # The course project reported 59-92 for 1,501 days and 48-78 for 1,251 days at 95% VaR.
    assert binomial_acceptance_interval(1501, 0.05) == (59, 92)
    assert binomial_acceptance_interval(1251, 0.05) == (48, 78)


def test_exceedance_definition():
    hits = exceedances(np.array([-10.0, -5.0, 3.0]), np.array([8.0, 8.0, 8.0]))
    assert hits.tolist() == [True, False, False]


def test_kupiec_accepts_correct_rate_and_rejects_double_rate():
    rng = np.random.default_rng(0)
    good = rng.random(2000) < 0.05
    bad = rng.random(2000) < 0.10
    assert kupiec_pof(good, 0.05)["p_value"] > 0.05
    assert kupiec_pof(bad, 0.05)["p_value"] < 0.001


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(1)
    independent = rng.random(2000) < 0.05
    clustered = np.zeros(2000, dtype=bool)
    for start in rng.choice(np.arange(0, 1990, 20), size=25, replace=False):
        clustered[start:start + 4] = True     # exceedances arrive in runs of 4
    assert christoffersen_independence(independent)["p_value"] > 0.05
    assert christoffersen_independence(clustered)["p_value"] < 0.001
    assert conditional_coverage(clustered, 0.05)["p_value"] < 0.001
