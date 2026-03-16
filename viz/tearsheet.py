"""
Tearsheet — institutional-quality performance visualization

Produces a single-page tearsheet with 6 panels:
1. Cumulative returns (vs benchmark)
2. Drawdown underwater chart
3. Rolling Sharpe ratio
4. Monthly return heatmap
5. Asset class exposure over time
6. Strategy signal contribution

Style: dark theme, publication-quality, suitable for README embedding.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from backtest.engine import BacktestResult
from backtest.metrics import PerformanceMetrics
from risk.exposure import compute_exposures

# Dark theme
plt.rcParams.update({
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "axes.edgecolor": "#0f3460",
    "axes.labelcolor": "#e0e0e0",
    "text.color": "#e0e0e0",
    "xtick.color": "#a0a0a0",
    "ytick.color": "#a0a0a0",
    "grid.color": "#0f3460",
    "grid.alpha": 0.4,
    "font.family": "monospace",
})

COLORS = {
    "equity": "#00d2ff",
    "benchmark": "#ff6b6b",
    "drawdown": "#e94560",
    "positive": "#00c853",
    "negative": "#ff1744",
    "neutral": "#607d8b",
}

CLASS_COLORS = {
    "equity": "#00d2ff",
    "bond": "#ffd700",
    "commodity": "#ff6b6b",
    "real_estate": "#00e676",
    "currency": "#aa00ff",
    "other": "#607d8b",
}


def generate_tearsheet(
    result: BacktestResult,
    metrics: PerformanceMetrics,
    benchmark_equity: pd.Series | None = None,
    save_path: str = "output/tearsheet.png",
) -> str:
    """Generate full performance tearsheet.

    Returns
    -------
    str
        Path to saved image.
    """
    fig = plt.figure(figsize=(20, 24))
    gs = gridspec.GridSpec(4, 2, hspace=0.35, wspace=0.25)

    # Title
    fig.suptitle(
        "ALPHA ENGINE — MULTI-STRATEGY CROSS-ASSET PLATFORM",
        fontsize=18,
        fontweight="bold",
        color="#00d2ff",
        y=0.98,
    )

    # Subtitle with key metrics
    subtitle = (
        f"Sharpe: {metrics.sharpe_ratio:.2f}  |  "
        f"CAGR: {metrics.cagr:.1%}  |  "
        f"Max DD: {metrics.max_drawdown:.1%}  |  "
        f"Sortino: {metrics.sortino_ratio:.2f}  |  "
        f"Calmar: {metrics.calmar_ratio:.2f}"
    )
    fig.text(0.5, 0.955, subtitle, ha="center", fontsize=12, color="#a0a0a0")

    # Panel 1: Cumulative returns
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(result.equity_curve.index, result.equity_curve.values,
             color=COLORS["equity"], linewidth=1.5, label="AlphaEngine")
    if benchmark_equity is not None:
        common = result.equity_curve.index.intersection(benchmark_equity.index)
        bm = benchmark_equity.loc[common]
        bm = bm / bm.iloc[0] * result.equity_curve.iloc[0]
        ax1.plot(common, bm.values, color=COLORS["benchmark"],
                 linewidth=1, alpha=0.7, label="SPY (benchmark)")
    ax1.set_title("Cumulative Returns", fontsize=14)
    ax1.set_ylabel("Growth of $1")
    ax1.legend(loc="upper left")
    ax1.grid(True)
    ax1.set_yscale("log")

    # Panel 2: Drawdown
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.fill_between(result.drawdown.index, result.drawdown.values, 0,
                     color=COLORS["drawdown"], alpha=0.5)
    ax2.set_title("Drawdown", fontsize=14)
    ax2.set_ylabel("Drawdown %")
    ax2.grid(True)

    # Panel 3: Rolling Sharpe
    ax3 = fig.add_subplot(gs[1, 1])
    rolling_sharpe = (
        result.daily_returns.rolling(252).mean()
        / result.daily_returns.rolling(252).std()
        * np.sqrt(252)
    )
    ax3.plot(rolling_sharpe.index, rolling_sharpe.values,
             color=COLORS["equity"], linewidth=1)
    ax3.axhline(y=0, color="#ff6b6b", linestyle="--", alpha=0.5)
    ax3.axhline(y=1, color="#00c853", linestyle="--", alpha=0.3)
    ax3.set_title("Rolling 1Y Sharpe Ratio", fontsize=14)
    ax3.set_ylabel("Sharpe")
    ax3.grid(True)

    # Panel 4: Monthly returns heatmap
    ax4 = fig.add_subplot(gs[2, :])
    monthly = result.daily_returns.resample("ME").sum()
    monthly_df = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "return": monthly.values,
    })
    pivot = monthly_df.pivot_table(values="return", index="year", columns="month")
    pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    im = ax4.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                    vmin=-0.05, vmax=0.05)
    ax4.set_xticks(range(12))
    ax4.set_xticklabels(pivot.columns)
    ax4.set_yticks(range(len(pivot.index)))
    ax4.set_yticklabels(pivot.index)
    ax4.set_title("Monthly Returns Heatmap", fontsize=14)
    plt.colorbar(im, ax=ax4, shrink=0.6, label="Monthly Return")

    # Add text annotations
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if abs(val) > 0.03 else "black"
                ax4.text(j, i, f"{val:.1%}", ha="center", va="center",
                        fontsize=7, color=color)

    # Panel 5: Asset class exposure
    ax5 = fig.add_subplot(gs[3, 0])
    exposures = compute_exposures(result.positions)
    for col in exposures.by_asset_class.columns:
        color = CLASS_COLORS.get(col, "#607d8b")
        ax5.fill_between(
            exposures.by_asset_class.index,
            0,
            exposures.by_asset_class[col].values,
            alpha=0.6,
            label=col,
            color=color,
        )
    ax5.set_title("Asset Class Exposure", fontsize=14)
    ax5.set_ylabel("Exposure")
    ax5.legend(loc="upper left", fontsize=8)
    ax5.grid(True)

    # Panel 6: Gross/Net exposure
    ax6 = fig.add_subplot(gs[3, 1])
    ax6.plot(result.gross_exposure.index, result.gross_exposure.values,
             color=COLORS["equity"], linewidth=1, label="Gross")
    net = result.positions.sum(axis=1)
    ax6.plot(net.index, net.values, color="#ffd700", linewidth=1, label="Net")
    ax6.set_title("Gross & Net Exposure", fontsize=14)
    ax6.set_ylabel("Exposure")
    ax6.legend()
    ax6.grid(True)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    return save_path


def generate_signal_chart(
    result: BacktestResult,
    save_path: str = "output/signal_contributions.png",
) -> str:
    """Chart showing how each strategy contributes to the combined signal."""
    n_signals = len(result.signal_outputs)
    fig, axes = plt.subplots(n_signals + 1, 1, figsize=(16, 3 * (n_signals + 1)),
                              sharex=True)

    for i, so in enumerate(result.signal_outputs):
        ax = axes[i]
        avg_signal = so.signals.mean(axis=1)
        ax.plot(avg_signal.index, avg_signal.values, linewidth=0.8)
        ax.set_title(f"{so.name} (avg cross-sectional signal)", fontsize=11)
        ax.axhline(y=0, color="#ff6b6b", linestyle="--", alpha=0.3)
        ax.grid(True)

    # Combined
    axes[-1].plot(result.combined_signal.mean(axis=1).index,
                  result.combined_signal.mean(axis=1).values,
                  color="#00d2ff", linewidth=1)
    axes[-1].set_title("Combined Signal", fontsize=11)
    axes[-1].axhline(y=0, color="#ff6b6b", linestyle="--", alpha=0.3)
    axes[-1].grid(True)

    fig.suptitle("Strategy Signal Contributions", fontsize=14, fontweight="bold",
                 color="#00d2ff")
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    return save_path


def generate_walk_forward_chart(
    wf_result,
    save_path: str = "output/walk_forward.png",
) -> str:
    """Visualize walk-forward validation results."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    # Panel 1: OOS equity curve
    ax1 = axes[0]
    if len(wf_result.oos_equity) > 0:
        ax1.plot(wf_result.oos_equity.index, wf_result.oos_equity.values,
                 color=COLORS["equity"], linewidth=1.5)
    ax1.set_title("Stitched Out-of-Sample Equity Curve", fontsize=14)
    ax1.set_ylabel("Growth of $1")
    ax1.grid(True)

    # Panel 2: Per-fold Sharpe comparison (IS vs OOS)
    ax2 = axes[1]
    fold_ids = [f.fold_id for f in wf_result.folds]
    is_sharpes = [f.is_sharpe for f in wf_result.folds]
    oos_sharpes = [f.oos_sharpe for f in wf_result.folds]

    x = np.arange(len(fold_ids))
    width = 0.35
    ax2.bar(x - width/2, is_sharpes, width, label="In-Sample", color="#00d2ff", alpha=0.7)
    ax2.bar(x + width/2, oos_sharpes, width, label="Out-of-Sample", color="#ffd700", alpha=0.7)
    ax2.set_xlabel("Fold")
    ax2.set_ylabel("Sharpe Ratio")
    ax2.set_title(
        f"Walk-Forward: IS vs OOS Sharpe (Decay Ratio: {wf_result.sharpe_decay_ratio:.2f})",
        fontsize=14,
    )
    ax2.legend()
    ax2.grid(True, axis="y")
    ax2.set_xticks(x)

    fig.suptitle("Walk-Forward Validation", fontsize=16, fontweight="bold",
                 color="#00d2ff")
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    return save_path
