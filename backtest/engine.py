"""
Backtest Engine — walk-forward simulation with realistic frictions

This is a PURE walk-forward engine: at time t, we only use data up to t-1.
No lookahead bias, no in-sample fitting, no parameter optimization.

Architecture:
1. Generate signals (each strategy independently)
2. Combine signals (inverse-vol weighted)
3. Size positions (vol-targeting)
4. Apply risk overlay (drawdown breakers)
5. Apply rebalance filter (reduce turnover)
6. Compute P&L with transaction costs

The engine returns raw arrays so the metrics module can
compute whatever statistics are needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.parameters import BACKTEST, RISK, BacktestParams, RiskParams
from portfolio.position_sizer import size_positions
from portfolio.risk_overlay import apply_drawdown_breaker, detect_correlation_crisis
from portfolio.strategy_combiner import combine_signals
from portfolio.transaction_costs import (
    apply_rebalance_filter,
    compute_transaction_costs,
)
from signals.base import SignalOutput


@dataclass(frozen=True)
class BacktestResult:
    """Complete backtest output."""
    # Time series
    equity_curve: pd.Series           # cumulative returns (starts at 1.0)
    daily_returns: pd.Series          # daily portfolio returns
    positions: pd.DataFrame           # actual positions held (date × ticker)
    gross_exposure: pd.Series         # sum of abs(positions)
    turnover: pd.Series               # daily turnover
    transaction_costs: pd.Series      # daily cost drag

    # Signal diagnostics
    signal_outputs: list[SignalOutput]
    combined_signal: pd.DataFrame

    # Risk overlay
    drawdown: pd.Series
    dd_scale: pd.Series               # drawdown breaker scaling factor


def run_backtest(
    signal_outputs: list[SignalOutput],
    returns: pd.DataFrame,
    risk_params: RiskParams | None = None,
    bt_params: BacktestParams | None = None,
) -> BacktestResult:
    """Run full backtest with risk management and transaction costs.

    Parameters
    ----------
    signal_outputs : list[SignalOutput]
        Pre-computed signal outputs from each strategy.
    returns : pd.DataFrame
        Asset returns (simple returns, date × ticker).
    risk_params : RiskParams
        Risk management configuration.
    bt_params : BacktestParams
        Backtesting configuration.

    Returns
    -------
    BacktestResult
    """
    rp = risk_params or RISK
    bp = bt_params or BACKTEST

    # Step 1: Combine signals
    combined = combine_signals(signal_outputs, returns)

    # Align all data to common index
    common_idx = combined.index.intersection(returns.index)
    # Skip burn-in period
    common_idx = common_idx[common_idx >= common_idx[bp.min_history_days]]
    combined = combined.loc[common_idx]
    ret = returns.loc[common_idx, combined.columns]

    # Step 2: Size positions via vol targeting
    # Fill NaN with 0: signals with insufficient history (e.g. value needs 5Y)
    # produce NaN early on. NaN = "no opinion" = flat position.
    combined = combined.fillna(0.0)
    raw_positions = size_positions(combined, ret, rp)
    raw_positions = raw_positions.fillna(0.0)

    # Step 3: Apply rebalance filter to reduce turnover
    positions = pd.DataFrame(0.0, index=raw_positions.index, columns=raw_positions.columns)
    current = pd.Series(0.0, index=raw_positions.columns)
    position_list = []

    for i, date in enumerate(raw_positions.index):
        target = raw_positions.loc[date]
        if i == 0:
            current = target.copy()
        else:
            delta = (target - current).abs()
            mask = delta > bp.rebalance_threshold
            new = current.copy()
            new[mask] = target[mask]
            current = new
        position_list.append(current.copy())

    positions = pd.DataFrame(position_list, index=raw_positions.index, columns=raw_positions.columns)

    # Step 4: Compute daily P&L BEFORE risk overlay (for drawdown calculation)
    daily_pnl = (positions.shift(1) * ret).sum(axis=1)
    daily_pnl.iloc[0] = 0
    equity_pre = (1 + daily_pnl).cumprod()

    # Step 5: Apply drawdown breaker
    positions_post = apply_drawdown_breaker(positions, equity_pre, rp)

    # Step 6: Apply correlation crisis scaling
    corr_scale = detect_correlation_crisis(ret, rp)
    positions_final = positions_post.mul(corr_scale, axis=0)

    # Step 7: Compute final P&L with transaction costs
    daily_returns = (positions_final.shift(1) * ret).sum(axis=1)
    daily_returns.iloc[0] = 0

    # Transaction costs
    tc = compute_transaction_costs(positions_final, bp)
    daily_returns_net = daily_returns + tc

    equity = (1 + daily_returns_net).cumprod()

    # Diagnostics
    gross_exp = positions_final.abs().sum(axis=1)
    turnover = positions_final.diff().abs().sum(axis=1)
    peak = equity.cummax()
    drawdown = (equity - peak) / peak

    return BacktestResult(
        equity_curve=equity,
        daily_returns=daily_returns_net,
        positions=positions_final,
        gross_exposure=gross_exp,
        turnover=turnover,
        transaction_costs=tc,
        signal_outputs=signal_outputs,
        combined_signal=combined,
        drawdown=drawdown,
        dd_scale=corr_scale,
    )
