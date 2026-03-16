"""
Drawdown Analytics — detailed drawdown decomposition

Understanding drawdowns is critical for risk management:
- Depth: how far did we fall?
- Duration: how long to recover?
- Frequency: how often do we draw down?

We track the top N drawdowns by depth and compute
recovery statistics for each.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DrawdownEvent:
    """Single drawdown episode."""
    peak_date: str
    trough_date: str
    recovery_date: str | None   # None if still in drawdown
    depth: float                # negative number
    duration_days: int          # peak to trough
    recovery_days: int | None   # trough to recovery


def analyze_drawdowns(
    equity_curve: pd.Series,
    top_n: int = 5,
) -> list[DrawdownEvent]:
    """Identify and analyze the top N drawdown events.

    Parameters
    ----------
    equity_curve : pd.Series
        Cumulative equity curve (starts at 1.0).
    top_n : int
        Number of worst drawdowns to return.

    Returns
    -------
    list[DrawdownEvent]
        Sorted by depth (worst first).
    """
    peak = equity_curve.cummax()
    dd = (equity_curve - peak) / peak

    # Find drawdown periods (contiguous below-peak segments)
    in_dd = dd < 0
    events = []

    # Group contiguous drawdown periods
    if not in_dd.any():
        return []

    groups = (~in_dd).cumsum()
    dd_groups = groups[in_dd]

    for group_id in dd_groups.unique():
        mask = groups == group_id
        dd_period = dd[mask & in_dd]
        if dd_period.empty:
            continue

        # Find the peak just before this drawdown
        peak_idx = dd_period.index[0]
        peak_pos = equity_curve.index.get_loc(peak_idx)
        if peak_pos > 0:
            peak_date = equity_curve.index[peak_pos - 1]
        else:
            peak_date = peak_idx

        trough_idx = dd_period.idxmin()
        depth = float(dd_period.min())

        # Find recovery date
        post_trough = equity_curve.loc[trough_idx:]
        peak_val = peak.loc[trough_idx]
        recovered = post_trough[post_trough >= peak_val]
        recovery_date = str(recovered.index[0].date()) if not recovered.empty else None

        duration = (trough_idx - peak_date).days
        recovery_days = (
            (recovered.index[0] - trough_idx).days
            if not recovered.empty
            else None
        )

        events.append(DrawdownEvent(
            peak_date=str(peak_date.date()) if hasattr(peak_date, 'date') else str(peak_date),
            trough_date=str(trough_idx.date()),
            recovery_date=recovery_date,
            depth=depth,
            duration_days=duration,
            recovery_days=recovery_days,
        ))

    # Sort by depth and return top N
    events.sort(key=lambda e: e.depth)
    return events[:top_n]
