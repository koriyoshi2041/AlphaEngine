"""
Data Transforms — pure functions for signal computation building blocks
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_volatility(returns: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Annualized rolling volatility (EWMA)."""
    return returns.ewm(span=window).std() * np.sqrt(252)


def ewma(series: pd.DataFrame, span: int) -> pd.DataFrame:
    """Exponentially weighted moving average."""
    return series.ewm(span=span).mean()


def cross_sectional_zscore(signals: pd.DataFrame) -> pd.DataFrame:
    """Rank-based cross-sectional z-score (robust to outliers)."""
    from scipy.stats import norm

    def _rank_z(row: pd.Series) -> pd.Series:
        if row.dropna().empty:
            return row * 0
        ranked = row.rank(pct=True)
        clipped = ranked.clip(0.01, 0.99)
        return pd.Series(norm.ppf(clipped), index=row.index)

    return signals.apply(_rank_z, axis=1)


def winsorize(signals: pd.DataFrame, n_std: float = 3.0) -> pd.DataFrame:
    """Clip extreme values to +/- n_std standard deviations."""
    mean = signals.mean()
    std = signals.std()
    lower = mean - n_std * std
    upper = mean + n_std * std
    return signals.clip(lower=lower, upper=upper, axis=1)


def normalize_signal(signals: pd.DataFrame) -> pd.DataFrame:
    """Normalize signals to [-1, +1] range per cross-section (for CS signals)."""
    abs_max = signals.abs().max(axis=1).replace(0, 1)
    return signals.div(abs_max, axis=0)


def normalize_signal_ts(signals: pd.DataFrame, lookback: int = 252) -> pd.DataFrame:
    """Normalize signals to [-1, +1] via tanh of expanding z-score.

    For TIME-SERIES signals (trend, VRP) where each asset's signal
    is independent. Uses expanding z-score to avoid lookahead, then
    tanh to map to [-1, +1] smoothly.
    """
    mean = signals.expanding(min_periods=63).mean()
    std = signals.expanding(min_periods=63).std().replace(0, 1)
    z = (signals - mean) / std
    return pd.DataFrame(np.tanh(z / 2), index=signals.index, columns=signals.columns)
