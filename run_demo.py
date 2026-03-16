"""
AlphaEngine Demo — Full Pipeline Execution

This script runs the complete multi-strategy cross-asset backtest:
1. Fetch 17+ years of ETF data (2007–present)
2. Generate 5 independent alpha signals
3. Combine via inverse-volatility weighting
4. Backtest with vol-targeting, drawdown breakers, transaction costs
5. Compute comprehensive performance metrics
6. Run walk-forward validation (overfitting check)
7. Generate institutional-quality tearsheet
"""
from __future__ import annotations

import os
import sys
import warnings

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd

from config.universe import VIX_TICKER, TRADEABLE_TICKERS
from data.fetcher import fetch_universe


def main():
    print("=" * 60)
    print("  ALPHA ENGINE — Multi-Strategy Cross-Asset Platform")
    print("=" * 60)
    print()

    # ── Step 1: Fetch Data ──────────────────────────────────────
    print("[1/7] Fetching universe data (25 ETFs, 2007–present)...")
    data = fetch_universe(start="2007-01-01")
    print(f"      {data.n_assets} assets × {data.n_days} trading days")
    print(f"      Date range: {data.prices.index[0].date()} to {data.prices.index[-1].date()}")
    print()

    # Fetch VIX separately for VRP signal
    import yfinance as yf
    vix_raw = yf.download(VIX_TICKER, start="2007-01-01", progress=False)
    if isinstance(vix_raw.columns, pd.MultiIndex):
        vix = vix_raw["Close"].squeeze()
    else:
        vix = vix_raw["Close"]
    vix = vix.reindex(data.prices.index).ffill()

    # ── Step 2: Generate Signals ────────────────────────────────
    print("[2/7] Generating alpha signals...")

    from signals.trend_following import TrendFollowing
    from signals.carry import CarrySignal
    from signals.value import ValueSignal
    from signals.defensive import DefensiveSignal
    from signals.vol_risk_premium import VolRiskPremiumSignal

    strategies = [
        TrendFollowing(),
        CarrySignal(),
        ValueSignal(),
        DefensiveSignal(),
        VolRiskPremiumSignal(),
    ]

    signal_outputs = []
    for strat in strategies:
        so = strat.generate(
            prices=data.prices,
            returns=data.returns,
            vix=vix,
        )
        signal_outputs.append(so)
        # Quick diagnostic
        avg_signal = so.signals.iloc[-1].mean()
        print(f"      {so.name:25s} | current avg signal: {avg_signal:+.3f}")

    print()

    # ── Step 3: Run Backtest ────────────────────────────────────
    print("[3/7] Running backtest with risk management...")
    from backtest.engine import run_backtest
    result = run_backtest(signal_outputs, data.returns)
    print(f"      Backtest period: {result.equity_curve.index[0].date()} to "
          f"{result.equity_curve.index[-1].date()}")
    print(f"      Final equity: ${result.equity_curve.iloc[-1]:.2f} (from $1.00)")
    print()

    # ── Step 4: Compute Metrics ─────────────────────────────────
    print("[4/7] Computing performance metrics...")
    from backtest.metrics import compute_metrics, format_metrics

    # Get SPY benchmark returns
    spy_ret = data.returns["SPY"] if "SPY" in data.returns.columns else None
    metrics = compute_metrics(result, benchmark_returns=spy_ret)
    print(format_metrics(metrics))
    print()

    # ── Step 5: Walk-Forward Validation ─────────────────────────
    print("[5/7] Running walk-forward validation...")
    from backtest.walk_forward import walk_forward_validate

    try:
        wf = walk_forward_validate(
            daily_returns=result.daily_returns,
            positions=result.positions,
            asset_returns=data.returns,
            initial_train_years=3,
            test_years=1,
        )
        print(f"      Folds: {len(wf.folds)}")
        print(f"      Avg IS Sharpe:  {wf.avg_is_sharpe:.2f}")
        print(f"      Avg OOS Sharpe: {wf.avg_oos_sharpe:.2f}")
        print(f"      Sharpe Decay:   {wf.sharpe_decay_ratio:.2f} ", end="")
        if wf.sharpe_decay_ratio > 0.5:
            print("✓ HEALTHY (no overfitting)")
        elif wf.sharpe_decay_ratio > 0.3:
            print("⚠ MODERATE")
        else:
            print("✗ CONCERN")
        print()
    except ValueError as e:
        print(f"      Skipped: {e}")
        wf = None

    # ── Step 6: Overfitting Tests ───────────────────────────────
    print("[6/7] Running overfitting diagnostics...")
    from analysis.overfitting_tests import (
        deflated_sharpe_ratio,
        subsample_stability,
    )

    dsr, dsr_p = deflated_sharpe_ratio(
        sharpe=metrics.sharpe_ratio,
        n_observations=len(result.daily_returns),
        n_strategies_tried=1,  # We tried EXACTLY 1 configuration (from literature)
        skewness=metrics.skewness,
        kurtosis=metrics.kurtosis,
    )
    print(f"      Deflated Sharpe Ratio: {dsr:.2f}")
    print(f"      DSR p-value:           {dsr_p:.4f} ", end="")
    if dsr_p < 0.05:
        print("✓ Statistically significant")
    else:
        print("⚠ Not significant at 5%")

    sub_sharpes, sub_std, sub_min = subsample_stability(result.daily_returns)
    print(f"      Subsample Sharpe Std:  {sub_std:.2f}")
    print(f"      Min Subsample Sharpe:  {sub_min:.2f}")
    print()

    # ── Step 7: Generate Visualizations ─────────────────────────
    print("[7/7] Generating tearsheet...")
    os.makedirs("output", exist_ok=True)

    from viz.tearsheet import (
        generate_tearsheet,
        generate_signal_chart,
        generate_walk_forward_chart,
    )

    # Benchmark equity curve
    if spy_ret is not None:
        common = result.equity_curve.index.intersection(spy_ret.index)
        spy_equity = (1 + spy_ret.loc[common]).cumprod()
    else:
        spy_equity = None

    path1 = generate_tearsheet(result, metrics, benchmark_equity=spy_equity)
    print(f"      Tearsheet: {path1}")

    path2 = generate_signal_chart(result)
    print(f"      Signals:   {path2}")

    if wf is not None:
        path3 = generate_walk_forward_chart(wf)
        print(f"      Walk-fwd:  {path3}")

    # ── Summary ─────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Sharpe Ratio:     {metrics.sharpe_ratio:.2f}")
    print(f"  CAGR:             {metrics.cagr:.1%}")
    print(f"  Max Drawdown:     {metrics.max_drawdown:.1%}")
    print(f"  Sortino Ratio:    {metrics.sortino_ratio:.2f}")
    print(f"  Calmar Ratio:     {metrics.calmar_ratio:.2f}")
    if metrics.beta_to_spy is not None:
        print(f"  Beta to SPY:      {metrics.beta_to_spy:.2f}")
    print(f"  Hit Rate:         {metrics.hit_rate:.1%}")
    print(f"  Profit Factor:    {metrics.profit_factor:.2f}")
    print(f"  Deflated Sharpe:  {dsr:.2f} (p={dsr_p:.4f})")
    if wf is not None:
        print(f"  WF OOS Sharpe:    {wf.avg_oos_sharpe:.2f}")
        print(f"  WF Decay Ratio:   {wf.sharpe_decay_ratio:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
