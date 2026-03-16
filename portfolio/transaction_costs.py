"""
Transaction Cost Model — realistic friction for ETF trading

We use a flat 5 bps round-trip cost, which is conservative for liquid ETFs:
- SPY bid-ask spread: ~0.3 bps
- Most sector ETFs: 1-3 bps
- Emerging market / commodity ETFs: 3-8 bps

Using 5 bps across the board is slightly pessimistic, which is what we want.
Better to underestimate performance in backtest than overestimate.

We also implement a rebalance threshold: only trade if the position
change exceeds 2% to avoid unnecessary turnover on tiny signal changes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.parameters import BACKTEST, BacktestParams


def compute_turnover(
    positions: pd.DataFrame,
) -> pd.Series:
    """Daily turnover = sum of absolute position changes."""
    delta = positions.diff().abs()
    return delta.sum(axis=1)


def apply_rebalance_filter(
    target_positions: pd.DataFrame,
    current_positions: pd.DataFrame,
    params: BacktestParams | None = None,
) -> pd.DataFrame:
    """Only update positions where change exceeds threshold.

    This reduces turnover significantly without materially
    affecting signal quality.
    """
    p = params or BACKTEST
    delta = (target_positions - current_positions).abs()
    mask = delta > p.rebalance_threshold
    new_positions = current_positions.copy()
    new_positions[mask] = target_positions[mask]
    return new_positions


def compute_transaction_costs(
    positions: pd.DataFrame,
    params: BacktestParams | None = None,
) -> pd.Series:
    """Transaction costs as a daily return drag.

    Returns negative values (costs) in return space.
    """
    p = params or BACKTEST
    turnover = compute_turnover(positions)
    cost_bps = p.transaction_cost_bps / 10_000
    return -turnover * cost_bps
