import numpy as np
import pandas as pd
from scipy import stats

from var_models.portfolio import Portfolio, Position
from var_models.var import (CopulaModel, TimeSeriesVaR, _gpd_quantile, delta_normal_var,
                            historical_var, monte_carlo_var, quantile_var)

KINDS = {"S": "log"}


def _one_stock(qty: float = 100.0) -> Portfolio:
    return Portfolio([Position("stock", "equity", qty, underlying="S")])


def test_quantile_var_of_normal_pnl_is_1645_sigma():
    pnl = np.random.default_rng(0).normal(0.0, 1000.0, 400_000)
    assert abs(quantile_var(pnl, 0.95) - 1644.9) < 15


def test_historical_var_on_one_stock_matches_quantile_of_revalued_pnl():
    rng = np.random.default_rng(1)
    changes = pd.DataFrame({"S": rng.normal(0, 0.01, 250)})
    today = pd.Series({"S": 50.0})
    expected = -np.quantile(100 * 50.0 * (np.exp(changes["S"]) - 1), 0.05)
    assert np.isclose(historical_var(_one_stock(), today, changes, KINDS, 0.95), expected)


def test_delta_normal_matches_closed_form_for_a_linear_position():
    rng = np.random.default_rng(2)
    changes = pd.DataFrame({"S": rng.normal(0.0005, 0.02, 500)})
    today = pd.Series({"S": 80.0})
    exposure = 100 * 80.0  # dP/d(log change) at zero
    expected = 1.6448536 * exposure * changes["S"].std() - exposure * changes["S"].mean()
    assert np.isclose(delta_normal_var(_one_stock(), today, changes, KINDS, 0.95), expected, rtol=1e-4)


def test_monte_carlo_var_close_to_analytic_for_normal_factors():
    rng = np.random.default_rng(3)
    x = rng.multivariate_normal([0, 0], [[1e-4, 5e-5], [5e-5, 1e-4]], 3000)
    changes = pd.DataFrame(x, columns=["A", "B"])
    kinds = {"A": "log", "B": "log"}
    pf = Portfolio([Position("a", "equity", 100, underlying="A"),
                    Position("b", "equity", 100, underlying="B")])
    today = pd.Series({"A": 100.0, "B": 100.0})
    model = CopulaModel.fit(changes)
    mc = monte_carlo_var(pf, today, model, kinds, 0.95, n_sims=40_000, rng=np.random.default_rng(4))
    analytic = 1.6449 * 10_000 * np.sqrt(1e-4 + 1e-4 + 2 * 5e-5)
    assert abs(mc / analytic - 1) < 0.08


def test_evt_tail_quantile_close_to_true_t_quantile():
    losses = stats.t.rvs(4, size=20_000, random_state=5)
    true_q = stats.t.ppf(0.99, 4)
    assert abs(_gpd_quantile(losses, 0.99) / true_q - 1) < 0.08


def test_time_series_var_reacts_to_a_volatility_burst():
    rng = np.random.default_rng(6)
    calm = rng.normal(0, 0.005, 450)
    stormy = np.concatenate([calm, rng.normal(0, 0.03, 50)])
    model = TimeSeriesVaR.fit(np.concatenate([calm, rng.normal(0, 0.005, 50)]))
    var_calm = model.var(np.concatenate([calm, rng.normal(0, 0.005, 50)]), 1e6, 0.95)
    var_storm = model.var(stormy, 1e6, 0.95)
    for name in ("garch", "arma_garch", "arma_garch_evt"):
        assert np.isfinite(var_storm[name]) and var_storm[name] > 0
        assert var_storm[name] > 1.5 * var_calm[name]
