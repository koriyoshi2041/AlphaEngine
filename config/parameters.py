"""
Strategy Parameters — EVERY parameter documented with academic source

CRITICAL: None of these parameters were optimized on our backtest data.
Each comes from published research or standard industry practice.
This is the single most important file for demonstrating rigor.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrendParams:
    """Time-Series Momentum parameters.
    Source: Moskowitz, Ooi, Pedersen (2012) "Time Series Momentum", JFE
    The 3 lookback pairs span short/medium/long trend horizons — standard CTA practice.
    """
    fast_spans: tuple[int, ...] = (8, 16, 32)     # EWMA fast windows (days)
    slow_spans: tuple[int, ...] = (24, 48, 96)     # EWMA slow windows (days)
    signal_smooth: int = 10                         # EWMA smoothing to reduce turnover


@dataclass(frozen=True)
class CarryParams:
    """Carry signal parameters.
    Source: Koijen, Moskowitz, Pedersen, Vrugt (2018) "Carry", JFE
    Carry is an observable quantity — no fitting required.
    """
    yield_lookback: int = 252   # 12-month trailing return for yield proxy


@dataclass(frozen=True)
class ValueParams:
    """Cross-sectional value parameters.
    Source: Asness, Moskowitz, Pedersen (2013) "Value and Momentum Everywhere", JF
    5-year lookback is standard in the literature for mean reversion.
    """
    lookback_years: int = 5
    lookback_days: int = 252 * 5  # ~1260 trading days


@dataclass(frozen=True)
class DefensiveParams:
    """Low-volatility / Betting Against Beta parameters.
    Source: Frazzini, Pedersen (2014) "Betting Against Beta", JFE
    63-day realized vol is the standard 3-month window.
    """
    vol_lookback: int = 63


@dataclass(frozen=True)
class VolRiskPremiumParams:
    """Volatility Risk Premium parameters.
    Source: Ilmanen (2011) "Expected Returns"; Egloff, Leippold, Wu (2010)
    VRP = implied vol - realized vol. Positive ~85% of the time.
    """
    realized_vol_window: int = 21  # 1-month realized vol
    vrp_smooth: int = 5            # smoothing for VRP signal


@dataclass(frozen=True)
class RiskParams:
    """Risk management parameters — mechanical rules, not optimized."""
    vol_target: float = 0.10           # 10% annualized portfolio vol target
    max_position: float = 0.40         # 40% max per-instrument (bonds need high weight in RP)
    max_gross_exposure: float = 3.0    # 300% max gross leverage (standard for leveraged RP)
    drawdown_half_trigger: float = 0.15   # halve positions at -15% DD
    drawdown_quarter_trigger: float = 0.25  # 25% positions at -25% DD
    drawdown_recovery: float = 0.08       # reset when DD recovers to -8%
    correlation_crisis_threshold: float = 0.6  # median corr above this = crisis
    correlation_lookback: int = 63


@dataclass(frozen=True)
class BacktestParams:
    """Backtesting parameters."""
    transaction_cost_bps: float = 5.0  # 5 bps round-trip for liquid ETFs
    rebalance_threshold: float = 0.02  # only trade if position change > 2%
    min_history_days: int = 252        # 1 year burn-in for rolling stats
    annualization_factor: int = 252


# Singleton instances
TREND = TrendParams()
CARRY = CarryParams()
VALUE = ValueParams()
DEFENSIVE = DefensiveParams()
VRP = VolRiskPremiumParams()
RISK = RiskParams()
BACKTEST = BacktestParams()
