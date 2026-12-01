"""End-to-end demo on synthetic data (offline, well under a minute).

    python demo.py

1. Simulates 1,250 business days of 8 risk factors (two equity regions, EUR/USD,
   two zero yields, one implied volatility) with fat tails and volatility clustering.
2. Values a long/short multi-currency portfolio of stocks, zero-coupon bonds and
   options by full revaluation.
3. Shows the PCA bucketing suggestion and a Cramér-von Mises check of the t copula.
4. Produces rolling one-day 95% VaR forecasts with six methods over the last 500 days
   and backtests them (binomial acceptance band, Kupiec, Christoffersen).
5. Saves the chart docs/var_backtest.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from var_models import backtest, copula, pca, synthetic  # noqa: E402
from var_models.portfolio import factor_changes  # noqa: E402
from var_models.rolling import METHODS, rolling_var  # noqa: E402

ALPHA = 0.95
BACKTEST_DAYS = 500


def main() -> pd.DataFrame:
    levels = synthetic.simulate_market(n_days=1250, seed=42)
    portfolio = synthetic.example_portfolio()
    kinds = synthetic.KINDS
    values = portfolio.value_history(levels)
    print(f"Portfolio value today: EUR {values.iloc[-1]:,.0f} "
          f"({len(portfolio.positions)} positions, {len(levels.columns)} risk factors)\n")

    changes = factor_changes(levels, kinds)
    print("PCA bucketing suggestion (last 250 days):")
    for bucket in pca.pca_buckets(changes.iloc[-250:], max_distance=0.15):
        print("  ", bucket)

    u = copula.pseudo_observations(changes.iloc[-250:].to_numpy())
    rho, nu = copula.fit_t_copula(u)
    gof = copula.cramer_von_mises_gof(u, rho, nu, n_boot=100, seed=1)
    print(f"\nt copula on the last 250 days: df = {nu:g}, "
          f"Cramér-von Mises p-value = {gof['p_value']:.2f}\n")

    print(f"Rolling {ALPHA:.0%} one-day VaR over the last {BACKTEST_DAYS} days ...")
    res = rolling_var(portfolio, levels, kinds, backtest_days=BACKTEST_DAYS,
                      alpha=ALPHA, n_sims=2000, seed=7)

    table = pd.DataFrame({m: backtest.backtest_summary(res["realised_pnl"], res[m], ALPHA)
                          for m in METHODS}).T
    table["mean_var_eur"] = res[list(METHODS)].mean().round(0)
    pd.set_option("display.width", 140)
    print(table[["exceedances", "accept_low", "accept_high", "inside_band", "kupiec_p",
                 "independence_p", "cond_coverage_p", "mean_var_eur"]].to_string(
        float_format=lambda x: f"{x:.3f}"))

    plot(res, ROOT / "docs" / "var_backtest.png")
    return table


def plot(res: pd.DataFrame, path: Path) -> None:
    """Realised daily P&L against the negative VaR of three representative methods."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(res.index, res["realised_pnl"], width=1.0, color="#9aa5b1", label="Realised P&L")
    for name, color in [("historical", "#1f4e79"), ("monte_carlo_t_copula", "#c0504d"),
                        ("arma_garch_evt", "#4f8a3c")]:
        ax.plot(res.index, -res[name], color=color, lw=1.4, label=f"-VaR {name}")
        hits = res["realised_pnl"] < -res[name]
        ax.scatter(res.index[hits], res["realised_pnl"][hits], color=color, s=12, zorder=3)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("One-day 95% VaR backtest on synthetic data (dots = exceedances)")
    ax.set_ylabel("EUR")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"\nSaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
