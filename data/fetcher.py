"""
Data Fetcher — download and align ETF universe data
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from config.universe import ALL_TICKERS, TRADEABLE_TICKERS


@dataclass(frozen=True)
class UniverseData:
    """Aligned universe price and return data."""
    prices: pd.DataFrame       # adjusted close (date × ticker)
    returns: pd.DataFrame      # simple returns
    log_returns: pd.DataFrame  # log returns
    excess_returns: pd.DataFrame  # log returns minus risk-free
    tickers: list[str]
    n_assets: int
    n_days: int


def fetch_universe(
    tickers: list[str] | None = None,
    start: str = "2007-01-01",
    end: str | None = None,
    risk_free_ticker: str = "SHY",
) -> UniverseData:
    """Fetch aligned price data for the ETF universe."""

    if tickers is None:
        tickers = TRADEABLE_TICKERS

    all_needed = list(set(tickers + [risk_free_ticker]))

    raw = yf.download(all_needed, start=start, end=end, auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = all_needed[:1]

    # Drop tickers with >30% missing
    valid_cols = prices.columns[prices.isna().mean() < 0.3]
    prices = prices[valid_cols].ffill(limit=5).dropna()

    # Compute returns
    log_ret = np.log(prices / prices.shift(1)).dropna()
    simple_ret = (prices / prices.shift(1) - 1).dropna()

    # Excess returns (subtract risk-free)
    if risk_free_ticker in log_ret.columns:
        rf = log_ret[risk_free_ticker]
        excess = log_ret.sub(rf, axis=0)
    else:
        excess = log_ret.copy()

    # Filter to requested tradeable tickers only
    available = [t for t in tickers if t in prices.columns]
    prices_out = prices[available].copy()
    log_ret_out = log_ret[available].copy()
    simple_ret_out = simple_ret[available].copy()
    excess_out = excess[available].copy()

    return UniverseData(
        prices=prices_out,
        returns=simple_ret_out,
        log_returns=log_ret_out,
        excess_returns=excess_out,
        tickers=available,
        n_assets=len(available),
        n_days=len(log_ret_out),
    )
