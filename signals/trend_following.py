"""
Trend Following — Time-Series Momentum (TSMOM)

Source: Moskowitz, Ooi, Pedersen (2012) "Time Series Momentum", JFE
Implementation: EWMA crossover system (fast/slow) across 3 horizons.
Each asset gets an independent trend signal — this is pure TSMOM,
NOT cross-sectional momentum (which has different economics).

The 3 speed pairs (8/24, 16/48, 32/96) span short/medium/long
trend horizons. Equal-weighting across speeds is standard CTA practice
to avoid over-fitting to a single lookback.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.parameters import TREND, TrendParams
from data.transforms import ewma, normalize_signal_ts
from signals.base import BaseSignal, SignalOutput


class TrendFollowing(BaseSignal):

    def __init__(self, params: TrendParams | None = None) -> None:
        self._params = params or TREND

    def name(self) -> str:
        return "trend_following"

    def generate(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        **kwargs,
    ) -> SignalOutput:
        p = self._params
        raw_signals = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

        # Average signal across 3 speed pairs
        n_pairs = len(p.fast_spans)
        for fast, slow in zip(p.fast_spans, p.slow_spans):
            fast_ma = ewma(prices, span=fast)
            slow_ma = ewma(prices, span=slow)
            # Signal = sign(fast - slow), continuous version
            diff = fast_ma - slow_ma
            # Normalize by rolling std of price to make scale-invariant
            roll_std = prices.rolling(slow).std().replace(0, np.nan)
            raw_signals += (diff / roll_std) / n_pairs

        # Smooth to reduce turnover (Moskowitz recommends light smoothing)
        smoothed = ewma(raw_signals, span=p.signal_smooth)

        # Normalize to [-1, +1] per TIME SERIES (not cross-sectional!)
        # Each asset's trend is independent — this is TSMOM, not CS momentum
        signals = normalize_signal_ts(smoothed)

        return SignalOutput(
            name=self.name(),
            raw_signals=smoothed,
            signals=signals,
            metadata={
                "fast_spans": p.fast_spans,
                "slow_spans": p.slow_spans,
                "n_speed_pairs": n_pairs,
            },
        )
