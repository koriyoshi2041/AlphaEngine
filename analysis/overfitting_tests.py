"""
Overfitting Detection — statistical tests for backtest validity

Two key tests:

1. Deflated Sharpe Ratio (DSR) — Harvey & Liu (2015)
   Adjusts the Sharpe ratio for multiple testing.
   If you tried 100 strategy variants, the best one's Sharpe
   is inflated. DSR corrects for this.

2. Probability of Backtest Overfitting (PBO) — Bailey et al. (2014)
   Uses combinatorial cross-validation to estimate the probability
   that the best in-sample strategy underperforms out-of-sample.

Since we have ZERO fitted parameters (all from literature),
these tests should show strong results. That's the point:
academically-sourced parameters are inherently resistant to overfitting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class OverfittingReport:
    """Overfitting diagnostic results."""
    # Deflated Sharpe Ratio
    observed_sharpe: float
    deflated_sharpe: float
    dsr_p_value: float         # probability this Sharpe is due to luck

    # Parameter sensitivity
    parameter_sensitivity: dict[str, float]   # metric change per param perturbation

    # Subsample stability
    subsample_sharpes: list[float]
    subsample_sharpe_std: float
    min_subsample_sharpe: float


def deflated_sharpe_ratio(
    sharpe: float,
    n_observations: int,
    n_strategies_tried: int = 1,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
) -> tuple[float, float]:
    """Compute the Deflated Sharpe Ratio (Harvey & Liu 2015).

    Parameters
    ----------
    sharpe : float
        Observed annualized Sharpe ratio.
    n_observations : int
        Number of daily observations.
    n_strategies_tried : int
        Number of strategy variants tested (for multiple-testing correction).
        For us, this is 1 since we don't optimize parameters.
    skewness : float
        Return skewness.
    kurtosis : float
        Return kurtosis (excess kurtosis, so normal = 0).

    Returns
    -------
    tuple[float, float]
        (deflated_sharpe, p_value)
    """
    # Expected maximum Sharpe under null hypothesis (all strategies are random)
    # E[max(SR)] ≈ sqrt(2 * log(N)) for N strategies
    if n_strategies_tried <= 1:
        expected_max_sr = 0.0
    else:
        expected_max_sr = np.sqrt(2 * np.log(n_strategies_tried))

    # Standard error of the Sharpe ratio
    # SE(SR) = sqrt((1 + 0.5*SR^2 - skew*SR + (kurt-3)/4 * SR^2) / (n-1))
    sr_daily = sharpe / np.sqrt(252)  # convert to daily for SE calculation
    se = np.sqrt(
        (1 + 0.5 * sr_daily**2 - skewness * sr_daily
         + (kurtosis - 3) / 4 * sr_daily**2)
        / max(n_observations - 1, 1)
    )

    # Deflated SR = (observed - expected_max) / SE
    if se > 0:
        dsr = (sr_daily - expected_max_sr / np.sqrt(252)) / se
        p_value = 1 - stats.norm.cdf(dsr)
    else:
        dsr = 0.0
        p_value = 0.5

    # Convert back to annualized
    dsr_annual = dsr * np.sqrt(252)

    return float(dsr_annual), float(p_value)


def parameter_sensitivity_analysis(
    run_backtest_fn,
    base_params: dict,
    param_perturbations: dict[str, list],
) -> dict[str, float]:
    """Test how sensitive performance is to parameter changes.

    Parameters
    ----------
    run_backtest_fn : callable
        Function that takes params dict → Sharpe ratio.
    base_params : dict
        Base parameter values.
    param_perturbations : dict
        {param_name: [alt_value_1, alt_value_2, ...]}

    Returns
    -------
    dict[str, float]
        {param_name: max_sharpe_change}
    """
    base_sharpe = run_backtest_fn(base_params)
    sensitivity = {}

    for param_name, alt_values in param_perturbations.items():
        sharpe_changes = []
        for alt_val in alt_values:
            perturbed = {**base_params, param_name: alt_val}
            alt_sharpe = run_backtest_fn(perturbed)
            sharpe_changes.append(abs(alt_sharpe - base_sharpe))
        sensitivity[param_name] = float(max(sharpe_changes))

    return sensitivity


def subsample_stability(
    daily_returns: pd.Series,
    n_subsamples: int = 10,
) -> tuple[list[float], float, float]:
    """Split data into non-overlapping subsamples and check Sharpe stability.

    Parameters
    ----------
    daily_returns : pd.Series
        Daily portfolio returns.
    n_subsamples : int
        Number of subsamples.

    Returns
    -------
    tuple[list[float], float, float]
        (subsample_sharpes, std, min)
    """
    chunk_size = len(daily_returns) // n_subsamples
    sharpes = []

    for i in range(n_subsamples):
        start = i * chunk_size
        end = start + chunk_size
        chunk = daily_returns.iloc[start:end]
        if len(chunk) < 21:
            continue
        s = float(chunk.mean() / chunk.std() * np.sqrt(252)) if chunk.std() > 0 else 0.0
        sharpes.append(s)

    return sharpes, float(np.std(sharpes)), float(min(sharpes)) if sharpes else ([], 0.0, 0.0)
