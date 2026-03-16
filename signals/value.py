"""
Value Signal — Cross-Sectional Mean Reversion

Source: Asness, Moskowitz, Pedersen (2013) "Value and Momentum Everywhere", JF
Implementation: 5-year cumulative return as "cheapness" measure.
Assets that have underperformed over 5 years are "cheap" (positive signal).
Assets that have outperformed are "expensive" (negative signal).

This is the opposite sign of momentum — that's the point.
Value and momentum are negatively correlated (-0.5 to -0.7),
which is why combining them is so powerful for diversification.

The 5-year lookback is standard in the literature and provides
enough mean-reversion horizon to separate from momentum (12M).
"""
from __future__ import annotations

import pandas as pd

from config.parameters import VALUE, ValueParams
from data.transforms import cross_sectional_zscore, normalize_signal
from signals.base import BaseSignal, SignalOutput


class ValueSignal(BaseSignal):

    def __init__(self, params: ValueParams | None = None) -> None:
        self._params = params or VALUE

    def name(self) -> str:
        return "value"

    def generate(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        **kwargs,
    ) -> SignalOutput:
        p = self._params

        # 5-year cumulative return
        long_term_return = prices.pct_change(p.lookback_days)

        # NEGATE: assets that went DOWN are "cheap" → positive signal
        value_raw = -long_term_return

        # Cross-sectional z-score
        value_cs = cross_sectional_zscore(value_raw)

        # Normalize to [-1, +1]
        signals = normalize_signal(value_cs)

        return SignalOutput(
            name=self.name(),
            raw_signals=value_raw,
            signals=signals,
            metadata={
                "lookback_years": p.lookback_years,
                "lookback_days": p.lookback_days,
                "description": "5Y mean reversion (negative of 5Y return)",
            },
        )
