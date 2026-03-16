"""
Performance Metrics — comprehensive risk-adjusted return analytics

All metrics are annualized using 252 trading days.
We compute both standard metrics (Sharpe, Sortino, max DD)
and advanced metrics (Calmar, tail ratio, hit rate, profit factor).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest.engine import BacktestResult
from config.parameters import BACKTEST


@dataclass(frozen=True)
class PerformanceMetrics:
    """Comprehensive performance statistics."""
    # Returns
    total_return: float
    cagr: float
    annual_vol: float

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown
    max_drawdown: float
    avg_drawdown: float
    max_dd_duration_days: int

    # Tail risk
    var_95: float          # 5% Value at Risk (daily)
    cvar_95: float         # 5% Conditional VaR
    skewness: float
    kurtosis: float
    tail_ratio: float      # 95th percentile / abs(5th percentile)

    # Trading
    avg_turnover: float    # annualized turnover
    avg_gross_exposure: float
    total_transaction_costs: float

    # Consistency
    hit_rate: float        # % of positive days
    profit_factor: float   # sum(wins) / abs(sum(losses))
    best_month: float
    worst_month: float
    pct_positive_months: float

    # Market exposure
    beta_to_spy: float | None
    correlation_to_spy: float | None


def compute_metrics(
    result: BacktestResult,
    benchmark_returns: pd.Series | None = None,
) -> PerformanceMetrics:
    """Compute all performance metrics from a backtest result."""
    ret = result.daily_returns
    n_years = len(ret) / BACKTEST.annualization_factor

    # Basic returns
    total_return = float(result.equity_curve.iloc[-1] / result.equity_curve.iloc[0] - 1)
    cagr = float((1 + total_return) ** (1 / max(n_years, 0.01)) - 1)
    annual_vol = float(ret.std() * np.sqrt(252))

    # Risk-adjusted
    sharpe = cagr / annual_vol if annual_vol > 0 else 0.0
    downside = ret[ret < 0].std() * np.sqrt(252)
    sortino = cagr / downside if downside > 0 else 0.0

    # Drawdown
    dd = result.drawdown
    max_dd = float(dd.min())
    avg_dd = float(dd[dd < 0].mean()) if (dd < 0).any() else 0.0

    # Max drawdown duration
    peak_dates = result.equity_curve.cummax()
    in_dd = result.equity_curve < peak_dates
    if in_dd.any():
        dd_groups = (~in_dd).cumsum()
        dd_lengths = in_dd.groupby(dd_groups).sum()
        max_dd_dur = int(dd_lengths.max())
    else:
        max_dd_dur = 0

    calmar = abs(cagr / max_dd) if max_dd != 0 else 0.0

    # Tail risk
    var_95 = float(ret.quantile(0.05))
    cvar_95 = float(ret[ret <= ret.quantile(0.05)].mean()) if len(ret[ret <= ret.quantile(0.05)]) > 0 else var_95
    skew = float(ret.skew())
    kurt = float(ret.kurtosis())
    p95 = ret.quantile(0.95)
    p05 = abs(ret.quantile(0.05))
    tail_ratio = float(p95 / p05) if p05 > 0 else 1.0

    # Trading
    avg_turnover = float(result.turnover.mean() * 252)
    avg_gross = float(result.gross_exposure.mean())
    total_tc = float(result.transaction_costs.sum())

    # Consistency
    hit_rate = float((ret > 0).mean())
    wins = ret[ret > 0].sum()
    losses = abs(ret[ret < 0].sum())
    profit_factor = float(wins / losses) if losses > 0 else float("inf")

    # Monthly returns
    monthly = ret.resample("ME").sum()
    best_month = float(monthly.max())
    worst_month = float(monthly.min())
    pct_pos_months = float((monthly > 0).mean())

    # Market exposure
    beta = None
    corr = None
    if benchmark_returns is not None:
        common = ret.index.intersection(benchmark_returns.index)
        if len(common) > 63:
            r = ret.loc[common]
            b = benchmark_returns.loc[common]
            cov = r.cov(b)
            var_b = b.var()
            beta = float(cov / var_b) if var_b > 0 else 0.0
            corr = float(r.corr(b))

    return PerformanceMetrics(
        total_return=total_return,
        cagr=cagr,
        annual_vol=annual_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        avg_drawdown=avg_dd,
        max_dd_duration_days=max_dd_dur,
        var_95=var_95,
        cvar_95=cvar_95,
        skewness=skew,
        kurtosis=kurt,
        tail_ratio=tail_ratio,
        avg_turnover=avg_turnover,
        avg_gross_exposure=avg_gross,
        total_transaction_costs=total_tc,
        hit_rate=hit_rate,
        profit_factor=profit_factor,
        best_month=best_month,
        worst_month=worst_month,
        pct_positive_months=pct_pos_months,
        beta_to_spy=beta,
        correlation_to_spy=corr,
    )


def format_metrics(m: PerformanceMetrics) -> str:
    """Pretty-print metrics for console output."""
    lines = [
        "=" * 60,
        "        ALPHA ENGINE — PERFORMANCE REPORT",
        "=" * 60,
        "",
        "RETURNS",
        f"  Total Return:      {m.total_return:>10.1%}",
        f"  CAGR:              {m.cagr:>10.1%}",
        f"  Annual Volatility: {m.annual_vol:>10.1%}",
        "",
        "RISK-ADJUSTED",
        f"  Sharpe Ratio:      {m.sharpe_ratio:>10.2f}",
        f"  Sortino Ratio:     {m.sortino_ratio:>10.2f}",
        f"  Calmar Ratio:      {m.calmar_ratio:>10.2f}",
        "",
        "DRAWDOWN",
        f"  Max Drawdown:      {m.max_drawdown:>10.1%}",
        f"  Avg Drawdown:      {m.avg_drawdown:>10.1%}",
        f"  Max DD Duration:   {m.max_dd_duration_days:>10d} days",
        "",
        "TAIL RISK",
        f"  VaR (95%):         {m.var_95:>10.2%}",
        f"  CVaR (95%):        {m.cvar_95:>10.2%}",
        f"  Skewness:          {m.skewness:>10.2f}",
        f"  Kurtosis:          {m.kurtosis:>10.2f}",
        f"  Tail Ratio:        {m.tail_ratio:>10.2f}",
        "",
        "TRADING",
        f"  Avg Turnover (ann):{m.avg_turnover:>10.1%}",
        f"  Avg Gross Exposure:{m.avg_gross_exposure:>10.1%}",
        f"  Total TC:          {m.total_transaction_costs:>10.4f}",
        "",
        "CONSISTENCY",
        f"  Hit Rate:          {m.hit_rate:>10.1%}",
        f"  Profit Factor:     {m.profit_factor:>10.2f}",
        f"  Best Month:        {m.best_month:>10.1%}",
        f"  Worst Month:       {m.worst_month:>10.1%}",
        f"  % Positive Months: {m.pct_positive_months:>10.1%}",
    ]

    if m.beta_to_spy is not None:
        lines += [
            "",
            "MARKET EXPOSURE",
            f"  Beta to SPY:       {m.beta_to_spy:>10.2f}",
            f"  Corr to SPY:       {m.correlation_to_spy:>10.2f}",
        ]

    lines += ["", "=" * 60]
    return "\n".join(lines)
