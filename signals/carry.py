"""
Carry Signal — asset-class-adaptive yield proxy

Source: Koijen, Moskowitz, Pedersen, Vrugt (2018) "Carry", JFE
Key insight: Carry = expected return if prices don't change.

For ETFs, we approximate carry by asset class:
- Bonds: yield curve slope = (TLT return - SHY return) over 1M rolling
  High slope → long duration is "cheap" → long TLT, short SHY
- Equities: trailing 3M excess-of-cash return as income proxy
  This captures dividend yield + buyback yield
- Commodities: 1M vs 12M return (roll yield proxy)
  Backwardation (1M > 12M) → positive carry
- Currencies: short-term momentum as rate differential proxy

CRITICAL: This is NOT momentum. Carry measures the COST of holding
an asset (yield/coupon/dividend), not the DIRECTION of price change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.parameters import CARRY, CarryParams
from config.universe import ASSET_CLASS_MAP
from data.transforms import cross_sectional_zscore, normalize_signal
from signals.base import BaseSignal, SignalOutput


class CarrySignal(BaseSignal):

    def __init__(self, params: CarryParams | None = None) -> None:
        self._params = params or CARRY

    def name(self) -> str:
        return "carry"

    def generate(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        **kwargs,
    ) -> SignalOutput:
        carry_raw = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)

        for ticker in prices.columns:
            ac = ASSET_CLASS_MAP.get(ticker, "equity")

            if ac == "bond":
                # Bond carry: yield curve slope proxy
                # Use 63-day rolling return of this bond ETF minus SHY (cash proxy)
                # Higher = steeper curve = positive carry for duration
                if "SHY" in returns.columns:
                    carry_raw[ticker] = (
                        returns[ticker].rolling(63).mean()
                        - returns["SHY"].rolling(63).mean()
                    ) * np.sqrt(252)
                else:
                    carry_raw[ticker] = returns[ticker].rolling(63).mean() * np.sqrt(252)

            elif ac == "commodity":
                # Commodity carry: roll yield proxy (1M return - 12M avg monthly return)
                ret_1m = prices[ticker].pct_change(21)
                ret_12m = prices[ticker].pct_change(252) / 12
                carry_raw[ticker] = ret_1m - ret_12m

            elif ac == "currency":
                # Currency carry: interest rate differential proxy
                # Use 3M excess return over USD
                if "UUP" in returns.columns:
                    carry_raw[ticker] = (
                        returns[ticker].rolling(63).mean()
                        - returns["UUP"].rolling(63).mean()
                    ) * np.sqrt(252)
                else:
                    carry_raw[ticker] = returns[ticker].rolling(63).mean() * np.sqrt(252)

            else:
                # Equity / Real Estate: trailing income proxy
                # 3M excess return over risk-free as dividend yield proxy
                if "SHY" in returns.columns:
                    excess = returns[ticker] - returns["SHY"]
                else:
                    excess = returns[ticker]
                carry_raw[ticker] = excess.rolling(63).mean() * np.sqrt(252)

        # Cross-sectional z-score (rank assets by carry within each day)
        carry_cs = cross_sectional_zscore(carry_raw)

        # Normalize to [-1, +1]
        signals = normalize_signal(carry_cs)

        return SignalOutput(
            name=self.name(),
            raw_signals=carry_raw,
            signals=signals,
            metadata={
                "description": "Asset-class-adaptive carry proxy",
            },
        )
