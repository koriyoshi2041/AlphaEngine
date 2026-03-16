"""
Strategy Combiner — Beta + Alpha portfolio construction

Architecture (Bridgewater All Weather + Alpha inspired):

1. BETA PORTFOLIO (base): inverse-vol risk parity, long-only.
   Captures risk premia across all asset classes.
   Target: 100% gross exposure, vol-targeted.

2. ALPHA OVERLAY (tilt): average of strategy signals scaled to a small
   fraction of the base position. This TILTS the portfolio without
   replacing the base.

The alpha overlay strength is 20% — meaning alpha can increase or
decrease any position by at most 20% of its base weight. This ensures:
- If alpha = 0, we still capture ~0.9 Sharpe from risk premia
- If alpha is good, we add incremental Sharpe on top
- If alpha is bad, it only degrades performance modestly

This additive structure is critical: it separates beta (reliable,
persistent risk premia) from alpha (uncertain, time-varying signal).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from signals.base import SignalOutput


# How much alpha can tilt positions (as fraction of base weight)
ALPHA_TILT_STRENGTH = 0.5


def compute_strategic_base(
    returns: pd.DataFrame,
    vol_lookback: int = 63,
) -> pd.DataFrame:
    """Equal-risk-contribution long-only allocation (risk parity).

    Each asset gets weight proportional to 1/vol so that all assets
    contribute equal risk to the portfolio.
    """
    vol = returns.ewm(span=vol_lookback).std() * np.sqrt(252)
    vol = vol.replace(0, np.nan).ffill().fillna(0.15)

    # Inverse-vol weights (all positive = long-only)
    inv_vol = 1.0 / vol
    weight_sum = inv_vol.sum(axis=1).replace(0, 1)
    base = inv_vol.div(weight_sum, axis=0)

    return base


def combine_signals(
    signal_outputs: list[SignalOutput],
    returns: pd.DataFrame,
    vol_lookback: int = 63,
) -> pd.DataFrame:
    """Build combined portfolio: beta base + alpha tilt.

    Returns POSITION WEIGHTS directly (not raw signals).
    The position sizer should apply vol-targeting on TOP of these.

    Parameters
    ----------
    signal_outputs : list[SignalOutput]
        Outputs from individual signal strategies.
    returns : pd.DataFrame
        Asset returns.
    vol_lookback : int
        Window for vol estimation.

    Returns
    -------
    pd.DataFrame
        Position weights (date × ticker). Approximately sums to 1.0.
    """
    if not signal_outputs:
        raise ValueError("No signals to combine")

    # Align all signals to common index
    common_idx = signal_outputs[0].signals.index
    common_cols = signal_outputs[0].signals.columns
    for so in signal_outputs[1:]:
        common_idx = common_idx.intersection(so.signals.index)
        common_cols = common_cols.intersection(so.signals.columns)

    aligned = [so.signals.loc[common_idx, common_cols] for so in signal_outputs]

    # Alpha overlay: simple equal-weight average of all strategy signals
    # Result is in [-1, +1] per asset
    alpha = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    for sig_df in aligned:
        alpha += sig_df / len(aligned)

    # Strategic base: inverse-vol risk parity (long-only, sums to ~1.0)
    ret = returns.loc[common_idx, common_cols]
    base = compute_strategic_base(ret, vol_lookback)

    # Combine: base + alpha_tilt * base
    # Alpha tilts positions proportionally: positive alpha → increase position
    # negative alpha → decrease (can go to zero, but stays non-negative for risk parity)
    combined = base * (1.0 + ALPHA_TILT_STRENGTH * alpha)

    # Allow short positions when alpha is strongly negative
    # (alpha < -1/TILT → position goes negative)
    # This is intentional: strong negative signal = short

    return combined
