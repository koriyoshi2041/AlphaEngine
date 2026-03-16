"""
Volatility Risk Premium (VRP) Signal

Source: Ilmanen (2011) "Expected Returns"; Egloff, Leippold, Wu (2010)
Key insight: Implied vol (VIX) almost always exceeds realized vol.
The spread (VRP = implied - realized) is positive ~85% of the time.

When VRP is HIGH → market is paying a large insurance premium
  → risk-seeking environment → overweight risky assets
When VRP is LOW or NEGATIVE → market stress
  → risk-off environment → underweight risky assets

This is a pure TIMING signal (same signal for all assets),
unlike the other strategies which are cross-sectional.
We map VRP to a risk-on/risk-off scalar that tilts the
entire portfolio, with asset-class-specific sensitivity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.parameters import VRP, VolRiskPremiumParams
from config.universe import ASSET_CLASS_MAP
from data.transforms import ewma
from signals.base import BaseSignal, SignalOutput


# Risk-on sensitivity by asset class
# Positive = benefits from risk-on; negative = benefits from risk-off
_RISK_ON_SENSITIVITY = {
    "equity": 1.0,
    "bond": -0.3,       # bonds are mild risk-off
    "commodity": 0.5,
    "real_estate": 0.7,
    "currency": 0.0,    # neutral
}


class VolRiskPremiumSignal(BaseSignal):

    def __init__(self, params: VolRiskPremiumParams | None = None) -> None:
        self._params = params or VRP

    def name(self) -> str:
        return "vol_risk_premium"

    def generate(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        **kwargs,
    ) -> SignalOutput:
        """
        Parameters
        ----------
        kwargs must contain:
            vix : pd.Series — VIX index levels (same DatetimeIndex as prices)
        """
        p = self._params

        vix = kwargs.get("vix")
        if vix is None:
            # Fallback: use cross-sectional vol as a proxy
            return self._fallback_signal(prices, returns)

        # Realized vol of SPY (or market proxy)
        market_col = "SPY" if "SPY" in returns.columns else returns.columns[0]
        realized_vol = (
            returns[market_col]
            .rolling(p.realized_vol_window)
            .std()
            * np.sqrt(252)
            * 100  # convert to percentage points to match VIX scale
        )

        # VRP = implied - realized (both in vol points)
        vrp = vix - realized_vol

        # Smooth the VRP signal
        vrp_smooth = ewma(vrp.to_frame("vrp"), span=p.vrp_smooth)["vrp"]

        # Z-score the VRP using expanding window (no lookahead)
        vrp_mean = vrp_smooth.expanding(min_periods=63).mean()
        vrp_std = vrp_smooth.expanding(min_periods=63).std().replace(0, 1)
        vrp_z = (vrp_smooth - vrp_mean) / vrp_std

        # Clip to [-2, +2] then map to [-1, +1]
        vrp_scalar = vrp_z.clip(-2, 2) / 2

        # Broadcast to all assets with asset-class sensitivity
        signals = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
        for ticker in prices.columns:
            asset_class = ASSET_CLASS_MAP.get(ticker, "equity")
            sensitivity = _RISK_ON_SENSITIVITY.get(asset_class, 0.0)
            signals[ticker] = vrp_scalar * sensitivity

        raw_signals = signals.copy()
        # Already in [-1, +1] from clip(-2,2)/2 × sensitivity — no CS normalization

        return SignalOutput(
            name=self.name(),
            raw_signals=raw_signals,
            signals=signals,
            metadata={
                "realized_vol_window": p.realized_vol_window,
                "vrp_smooth": p.vrp_smooth,
                "vrp_mean_last": float(vrp_smooth.iloc[-1]) if len(vrp_smooth) > 0 else None,
                "description": "VIX - realized vol, mapped to risk-on/off tilt",
            },
        )

    def _fallback_signal(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
    ) -> SignalOutput:
        """When VIX data unavailable, use cross-sectional vol regime."""
        p = self._params
        market_vol = (
            returns.mean(axis=1)
            .rolling(p.realized_vol_window)
            .std()
            * np.sqrt(252)
        )
        vol_z = (
            (market_vol - market_vol.expanding(63).mean())
            / market_vol.expanding(63).std().replace(0, 1)
        )
        # High vol = risk-off (negative signal for risk assets)
        risk_scalar = -vol_z.clip(-2, 2) / 2

        signals = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
        for ticker in prices.columns:
            asset_class = ASSET_CLASS_MAP.get(ticker, "equity")
            sensitivity = _RISK_ON_SENSITIVITY.get(asset_class, 0.0)
            signals[ticker] = risk_scalar * sensitivity

        return SignalOutput(
            name=self.name(),
            raw_signals=signals.copy(),
            signals=signals,
            metadata={
                "fallback": True,
                "description": "Cross-sectional vol regime (VIX unavailable)",
            },
        )
