"""
Defensive / Betting Against Beta Signal

Source: Frazzini, Pedersen (2014) "Betting Against Beta", JFE
Key insight: Low-beta / low-vol assets earn higher risk-adjusted returns
than CAPM predicts (the "low-volatility anomaly").

Implementation:
1. Compute 63-day realized volatility for each asset
2. Rank assets: lowest-vol → highest signal (long)
3. This creates a defensive tilt that systematically
   overweights "boring" assets and underweights "exciting" ones

The anomaly persists because of leverage constraints:
- Most investors can't lever up low-vol assets
- So they chase high-vol "lottery" assets instead
- This creates a persistent mispricing that we exploit
"""
from __future__ import annotations

import pandas as pd

from config.parameters import DEFENSIVE, DefensiveParams
from data.transforms import cross_sectional_zscore, normalize_signal
from signals.base import BaseSignal, SignalOutput


class DefensiveSignal(BaseSignal):

    def __init__(self, params: DefensiveParams | None = None) -> None:
        self._params = params or DEFENSIVE

    def name(self) -> str:
        return "defensive"

    def generate(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        **kwargs,
    ) -> SignalOutput:
        p = self._params

        # 63-day realized volatility (annualized)
        realized_vol = returns.rolling(p.vol_lookback).std() * (252 ** 0.5)

        # NEGATE: low vol → high signal (we want to be LONG low-vol assets)
        defensive_raw = -realized_vol

        # Cross-sectional z-score
        defensive_cs = cross_sectional_zscore(defensive_raw)

        # Normalize to [-1, +1]
        signals = normalize_signal(defensive_cs)

        return SignalOutput(
            name=self.name(),
            raw_signals=defensive_raw,
            signals=signals,
            metadata={
                "vol_lookback": p.vol_lookback,
                "description": "Inverse realized vol (BAB proxy)",
            },
        )
