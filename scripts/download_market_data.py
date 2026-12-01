"""Build a REAL risk-factor table from free public sources (optional, needs internet).

The original course project used licensed market data that I cannot publish. This
script builds a comparable table from free sources so the same code can run on
real prices:

* equities and EUR/USD from Yahoo Finance (via ``yfinance``),
* US zero-ish yields (constant-maturity Treasury, percent) from FRED's public CSV,
* the option volatility factor is proxied by a 20-day realised volatility of the
  option's underlying (no free implied-volatility history is available).

    pip install yfinance
    python scripts/download_market_data.py --start 2017-08-01 --end 2024-04-12

The output ``data/risk_factors.csv`` has the same columns as ``synthetic.FACTORS``,
so ``Portfolio``, ``rolling_var`` and the backtests run on it unchanged. The tickers
below are only examples; change them freely.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EQUITIES = {"EQ_EU_A": "SAP.DE", "EQ_EU_B": "SIE.DE", "EQ_US_A": "AAPL", "EQ_US_B": "MSFT"}
FX = {"EURUSD": "EURUSD=X"}
FRED = {"EUR_2Y": "DGS2", "USD_5Y": "DGS5"}   # EUR_2Y is proxied by the US 2Y here
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def yahoo_close(symbols: dict[str, str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    out = {}
    for name, symbol in symbols.items():
        close = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)["Close"]
        out[name] = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
    return pd.DataFrame(out)


def fred_series(series: dict[str, str]) -> pd.DataFrame:
    out = {}
    for name, sid in series.items():
        df = pd.read_csv(FRED_CSV.format(series=sid), index_col=0, parse_dates=True,
                         na_values=".")
        out[name] = df.iloc[:, 0]
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2017-08-01")
    ap.add_argument("--end", default="2024-04-12")
    args = ap.parse_args()

    prices = yahoo_close({**EQUITIES, **FX}, args.start, args.end)
    rates = fred_series(FRED).loc[args.start:args.end]
    table = prices.join(rates, how="left").ffill().dropna()
    log_ret = np.log(table["EQ_US_A"]).diff()
    table["VOL_US_A"] = log_ret.rolling(20).std() * np.sqrt(252)
    table = table.dropna()

    dest = ROOT / "data" / "risk_factors.csv"
    dest.parent.mkdir(exist_ok=True)
    table.to_csv(dest)
    print(f"wrote {dest.relative_to(ROOT)}: {len(table)} days, {table.shape[1]} factors")


if __name__ == "__main__":
    main()
