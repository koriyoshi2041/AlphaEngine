"""
Exposure Analytics — decompose portfolio by asset class, factor, and regime

Understanding WHERE your risk is concentrated is as important
as understanding HOW MUCH risk you're taking.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.universe import ASSET_CLASS_MAP


@dataclass(frozen=True)
class ExposureReport:
    """Portfolio exposure decomposition."""
    by_asset_class: pd.DataFrame   # time series of exposure per class
    by_ticker: pd.DataFrame        # average position per ticker
    net_exposure: pd.Series        # net long/short over time
    long_exposure: pd.Series
    short_exposure: pd.Series


def compute_exposures(positions: pd.DataFrame) -> ExposureReport:
    """Decompose positions into exposure buckets.

    Parameters
    ----------
    positions : pd.DataFrame
        Portfolio positions (date × ticker).

    Returns
    -------
    ExposureReport
    """
    # By asset class
    classes = {}
    for ticker in positions.columns:
        ac = ASSET_CLASS_MAP.get(ticker, "other")
        if ac not in classes:
            classes[ac] = []
        classes[ac].append(ticker)

    by_class = pd.DataFrame(index=positions.index)
    for ac, tickers in classes.items():
        by_class[ac] = positions[tickers].sum(axis=1)

    # By ticker (time-averaged)
    by_ticker = positions.mean().to_frame("avg_weight").sort_values("avg_weight", ascending=False)

    # Net / long / short exposure
    net = positions.sum(axis=1)
    long_exp = positions.clip(lower=0).sum(axis=1)
    short_exp = positions.clip(upper=0).sum(axis=1)

    return ExposureReport(
        by_asset_class=by_class,
        by_ticker=by_ticker,
        net_exposure=net,
        long_exposure=long_exp,
        short_exposure=short_exp,
    )
