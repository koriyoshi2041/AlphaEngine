"""
Risk Overlay — drawdown circuit breakers and correlation crisis detection

These are MECHANICAL rules, not optimized parameters:
1. Drawdown breakers: standard fund risk management (halve at -10%, quarter at -15%)
2. Correlation crisis: when median pairwise correlation spikes, diversification
   breaks down → reduce all positions

The drawdown thresholds come from standard fund management practice:
- -10% triggers most institutional risk reviews
- -15% is a typical "hard stop" for many allocations
- Recovery at -5% prevents whipsaw (standard hysteresis)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.parameters import RISK, RiskParams


def compute_drawdown(equity_curve: pd.Series) -> pd.Series:
    """Running drawdown from peak."""
    peak = equity_curve.cummax()
    return (equity_curve - peak) / peak


def apply_drawdown_breaker(
    positions: pd.DataFrame,
    equity_curve: pd.Series,
    params: RiskParams | None = None,
) -> pd.DataFrame:
    """Apply drawdown-based position scaling.

    When drawdown breaches thresholds, mechanically reduce positions.
    Uses hysteresis to avoid whipsaw: only reset when DD recovers.
    """
    p = params or RISK
    dd = compute_drawdown(equity_curve)

    # State machine: FULL → HALF → QUARTER → (recovery) → FULL
    scale = pd.Series(1.0, index=positions.index)
    state = "FULL"

    for i in range(len(dd)):
        d = dd.iloc[i]
        if state == "FULL":
            if d < -p.drawdown_quarter_trigger:
                state = "QUARTER"
                scale.iloc[i] = 0.25
            elif d < -p.drawdown_half_trigger:
                state = "HALF"
                scale.iloc[i] = 0.5
        elif state == "HALF":
            if d < -p.drawdown_quarter_trigger:
                state = "QUARTER"
                scale.iloc[i] = 0.25
            elif d > -p.drawdown_recovery:
                state = "FULL"
                scale.iloc[i] = 1.0
            else:
                scale.iloc[i] = 0.5
        elif state == "QUARTER":
            if d > -p.drawdown_recovery:
                state = "FULL"
                scale.iloc[i] = 1.0
            elif d > -p.drawdown_half_trigger:
                state = "HALF"
                scale.iloc[i] = 0.5
            else:
                scale.iloc[i] = 0.25

    return positions.mul(scale, axis=0)


def detect_correlation_crisis(
    returns: pd.DataFrame,
    params: RiskParams | None = None,
) -> pd.Series:
    """Detect periods of abnormally high cross-asset correlation.

    Returns a scaling factor (0.5 during crisis, 1.0 otherwise).

    Uses sampled windows (every 5 days) for efficiency — correlation
    regimes persist for weeks/months so daily granularity is unnecessary.
    """
    p = params or RISK
    n = len(returns)
    lookback = p.correlation_lookback
    N = returns.shape[1]
    triu_mask = np.triu(np.ones((N, N), dtype=bool), k=1)

    med_corrs = pd.Series(0.0, index=returns.index)

    # Sample every 5 days for speed, forward-fill between
    step = 5
    for i in range(lookback, n, step):
        window = returns.iloc[i - lookback:i]
        corr_mat = window.corr().values
        upper = corr_mat[triu_mask]
        val = float(np.nanmedian(upper))
        end = min(i + step, n)
        med_corrs.iloc[i:end] = val

    # Crisis = median correlation above threshold
    crisis = med_corrs > p.correlation_crisis_threshold
    scale = pd.Series(1.0, index=returns.index)
    scale[crisis] = 0.5

    return scale
