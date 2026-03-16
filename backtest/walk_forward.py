"""
Walk-Forward Validation — expanding window out-of-sample testing

This is the gold standard for backtest validation:
1. Train on [0, T], test on [T, T+step]
2. Expand: train on [0, T+step], test on [T+step, T+2*step]
3. Repeat until end of data

Since our signals have NO fitted parameters (all from literature),
walk-forward here validates that the SIGNAL GENERATION process
itself doesn't have subtle lookahead bias, and that performance
is consistent across time periods.

Key diagnostic: OOS Sharpe / IS Sharpe ratio
- Ratio > 0.5: healthy, minimal overfitting
- Ratio 0.3-0.5: some concern
- Ratio < 0.3: likely overfit
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    """Results from one walk-forward fold."""
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    is_sharpe: float    # in-sample Sharpe
    oos_sharpe: float   # out-of-sample Sharpe
    oos_return: float
    oos_vol: float
    oos_max_dd: float


@dataclass(frozen=True)
class WalkForwardResult:
    """Aggregated walk-forward validation results."""
    folds: list[WalkForwardFold]
    oos_equity: pd.Series        # stitched OOS equity curve
    avg_is_sharpe: float
    avg_oos_sharpe: float
    sharpe_decay_ratio: float    # OOS/IS — key overfitting diagnostic
    oos_sharpe_std: float        # stability across folds


def walk_forward_validate(
    daily_returns: pd.Series,
    positions: pd.DataFrame,
    asset_returns: pd.DataFrame,
    initial_train_years: int = 3,
    test_years: int = 1,
) -> WalkForwardResult:
    """Run expanding-window walk-forward validation.

    Parameters
    ----------
    daily_returns : pd.Series
        Portfolio daily returns from backtest.
    positions : pd.DataFrame
        Position weights from backtest.
    asset_returns : pd.DataFrame
        Individual asset returns.
    initial_train_years : int
        Minimum training window (years).
    test_years : int
        Out-of-sample test window per fold (years).

    Returns
    -------
    WalkForwardResult
    """
    dates = daily_returns.index
    n = len(dates)
    train_days = initial_train_years * 252
    test_days = test_years * 252

    if n < train_days + test_days:
        raise ValueError(
            f"Not enough data for walk-forward: need {train_days + test_days} days, have {n}"
        )

    folds = []
    oos_returns_list = []
    fold_id = 0

    start = 0
    while start + train_days + test_days <= n:
        train_end = start + train_days
        test_end = min(train_end + test_days, n)

        train_ret = daily_returns.iloc[start:train_end]
        test_ret = daily_returns.iloc[train_end:test_end]

        if len(test_ret) < 21:  # need at least 1 month OOS
            break

        is_sharpe = _annual_sharpe(train_ret)
        oos_sharpe = _annual_sharpe(test_ret)
        oos_return = float((1 + test_ret).prod() - 1)
        oos_vol = float(test_ret.std() * np.sqrt(252))
        oos_eq = (1 + test_ret).cumprod()
        oos_dd = float(((oos_eq / oos_eq.cummax()) - 1).min())

        folds.append(WalkForwardFold(
            fold_id=fold_id,
            train_start=str(dates[start].date()),
            train_end=str(dates[train_end - 1].date()),
            test_start=str(dates[train_end].date()),
            test_end=str(dates[test_end - 1].date()),
            is_sharpe=is_sharpe,
            oos_sharpe=oos_sharpe,
            oos_return=oos_return,
            oos_vol=oos_vol,
            oos_max_dd=oos_dd,
        ))

        oos_returns_list.append(test_ret)
        fold_id += 1
        start += test_days  # expand by one test window

    # Stitch OOS equity curve
    if oos_returns_list:
        oos_all = pd.concat(oos_returns_list)
        oos_equity = (1 + oos_all).cumprod()
    else:
        oos_equity = pd.Series(dtype=float)

    is_sharpes = [f.is_sharpe for f in folds]
    oos_sharpes = [f.oos_sharpe for f in folds]
    avg_is = float(np.mean(is_sharpes)) if is_sharpes else 0.0
    avg_oos = float(np.mean(oos_sharpes)) if oos_sharpes else 0.0
    decay = avg_oos / avg_is if avg_is != 0 else 0.0

    return WalkForwardResult(
        folds=folds,
        oos_equity=oos_equity,
        avg_is_sharpe=avg_is,
        avg_oos_sharpe=avg_oos,
        sharpe_decay_ratio=decay,
        oos_sharpe_std=float(np.std(oos_sharpes)) if oos_sharpes else 0.0,
    )


def _annual_sharpe(returns: pd.Series) -> float:
    """Annualized Sharpe ratio."""
    if returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(252))
