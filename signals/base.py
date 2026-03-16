"""
Signal Base — abstract interface for all alpha signals

Every signal module MUST return a DataFrame with:
- Index: DatetimeIndex (trading days)
- Columns: ticker symbols
- Values: signal strength in [-1, +1]
  +1 = maximum long conviction
  -1 = maximum short conviction
   0 = no opinion

This uniform interface is how institutional multi-strategy
platforms (AQR, Man, Two Sigma) combine heterogeneous alphas.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SignalOutput:
    """Standardized output from any signal strategy."""
    name: str                    # strategy identifier
    raw_signals: pd.DataFrame    # before normalization
    signals: pd.DataFrame        # normalized to [-1, +1]
    metadata: dict               # strategy-specific diagnostics


class BaseSignal(ABC):
    """Abstract base class for all signal generators."""

    @abstractmethod
    def name(self) -> str:
        """Human-readable strategy name."""

    @abstractmethod
    def generate(
        self,
        prices: pd.DataFrame,
        returns: pd.DataFrame,
        **kwargs,
    ) -> SignalOutput:
        """Compute signals for the universe.

        Parameters
        ----------
        prices : pd.DataFrame
            Adjusted close prices (date × ticker).
        returns : pd.DataFrame
            Simple or log returns (date × ticker).
        **kwargs
            Strategy-specific inputs (e.g. VIX for VRP).

        Returns
        -------
        SignalOutput with normalized signals.
        """
