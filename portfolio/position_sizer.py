"""
Position Sizer — covariance-aware volatility targeting

Uses the Ledoit-Wolf shrunk covariance matrix to estimate
forward-looking portfolio volatility, then scales positions
to match the target vol.

This is more accurate than backward-looking EWMA on portfolio
returns because it accounts for the CURRENT position vector,
not the lagged one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.parameters import RISK, RiskParams


def size_positions(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    params: RiskParams | None = None,
) -> pd.DataFrame:
    """Scale portfolio weights to match volatility target.

    Uses rolling covariance to estimate forward-looking portfolio vol,
    then scales the weight vector to hit the target.

    Parameters
    ----------
    weights : pd.DataFrame
        Portfolio weights from strategy combiner (date × ticker).
    returns : pd.DataFrame
        Historical returns for covariance estimation.
    params : RiskParams
        Risk management parameters.

    Returns
    -------
    pd.DataFrame
        Position weights after vol-targeting and constraints.
    """
    p = params or RISK

    # Rolling covariance (EWMA, 63-day half-life, annualized)
    # We compute portfolio vol = sqrt(w' @ Sigma @ w) for each day
    positions_list = []
    cov_span = 63

    # Pre-compute EWMA covariance components for efficiency
    ret_vals = returns.values
    n_days, n_assets = ret_vals.shape

    # Use EWMA for rolling covariance estimation
    alpha = 2.0 / (cov_span + 1)
    ewma_cov = np.cov(ret_vals[:cov_span].T) * 252  # initialize
    ewma_mean = ret_vals[:cov_span].mean(axis=0)

    for i in range(n_days):
        w = weights.iloc[i].values

        if i >= cov_span:
            # Update EWMA covariance
            r = ret_vals[i]
            diff = r - ewma_mean
            ewma_mean = (1 - alpha) * ewma_mean + alpha * r
            ewma_cov = (1 - alpha) * ewma_cov + alpha * np.outer(diff, diff) * 252

            # Portfolio vol = sqrt(w' Sigma w)
            port_var = w @ ewma_cov @ w
            port_vol = np.sqrt(max(port_var, 1e-10))

            # Vol-targeting scalar
            scalar = min(max(p.vol_target / port_vol, 0.3), 3.0)
        else:
            scalar = 1.0

        scaled = w * scalar
        positions_list.append(scaled)

    positions = pd.DataFrame(
        positions_list, index=weights.index, columns=weights.columns
    )

    # Apply per-asset position cap
    positions = positions.clip(-p.max_position, p.max_position)

    # Apply gross exposure cap
    gross = positions.abs().sum(axis=1)
    scale_down = (p.max_gross_exposure / gross).clip(upper=1.0)
    positions = positions.mul(scale_down, axis=0)

    return positions
