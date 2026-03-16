"""
Covariance Estimation — shrinkage estimator for robust risk models

The sample covariance matrix is notoriously noisy with N assets
and T observations. Ledoit-Wolf (2004) shrinkage toward a structured
target is the standard fix:

  Σ_shrunk = α × Σ_target + (1 - α) × Σ_sample

where α is the optimal shrinkage intensity estimated from the data.
We use the constant-correlation target (Ledoit-Wolf 2003).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def shrunk_covariance(
    returns: pd.DataFrame,
    lookback: int = 252,
) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance estimator.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset returns (date × ticker).
    lookback : int
        Rolling window for estimation.

    Returns
    -------
    pd.DataFrame
        Shrunk covariance matrix (ticker × ticker).
    """
    recent = returns.iloc[-lookback:]
    X = recent.values
    T, N = X.shape

    # Sample covariance
    sample_cov = np.cov(X, rowvar=False, bias=False)

    # Target: constant correlation model
    std = np.sqrt(np.diag(sample_cov))
    corr_matrix = sample_cov / np.outer(std, std)
    np.fill_diagonal(corr_matrix, 1.0)
    avg_corr = (corr_matrix.sum() - N) / (N * (N - 1))
    target = avg_corr * np.outer(std, std)
    np.fill_diagonal(target, np.diag(sample_cov))

    # Optimal shrinkage intensity (Ledoit-Wolf formula)
    X_centered = X - X.mean(axis=0)

    # Compute the Frobenius norms for the shrinkage formula
    delta = sample_cov - target
    delta_sq_sum = (delta ** 2).sum()

    # Estimate the squared Frobenius norm of the error
    sum_pi = 0.0
    for t in range(T):
        outer = np.outer(X_centered[t], X_centered[t])
        sum_pi += ((outer - sample_cov) ** 2).sum()
    pi = sum_pi / T

    # Shrinkage intensity
    alpha = min(max(pi / (T * delta_sq_sum), 0.0), 1.0) if delta_sq_sum > 0 else 0.5

    shrunk = alpha * target + (1 - alpha) * sample_cov

    return pd.DataFrame(shrunk, index=returns.columns, columns=returns.columns)


def rolling_correlation_matrix(
    returns: pd.DataFrame,
    lookback: int = 63,
) -> pd.DataFrame:
    """Most recent rolling correlation matrix."""
    recent = returns.iloc[-lookback:]
    return recent.corr()
