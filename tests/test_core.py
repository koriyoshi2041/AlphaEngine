"""
AlphaEngine Test Suite — comprehensive unit tests

Tests use synthetic data to avoid network dependencies.
All tests should complete in < 10 seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ── Test Data Fixtures ──────────────────────────────────────────


def make_prices(n_days: int = 500, n_assets: int = 5, seed: int = 42) -> pd.DataFrame:
    """Generate realistic-looking price data."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    tickers = [f"ETF{i}" for i in range(n_assets)]
    returns = rng.normal(0.0003, 0.015, (n_days, n_assets))
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(returns, axis=0)),
        index=dates,
        columns=tickers,
    )
    return prices


def make_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


@pytest.fixture
def prices():
    return make_prices()


@pytest.fixture
def returns(prices):
    return make_returns(prices)


# ── Transform Tests ─────────────────────────────────────────────


class TestTransforms:
    def test_rolling_volatility_shape(self, returns):
        from data.transforms import rolling_volatility
        vol = rolling_volatility(returns)
        assert vol.shape == returns.shape

    def test_rolling_volatility_positive(self, returns):
        from data.transforms import rolling_volatility
        vol = rolling_volatility(returns)
        assert (vol.dropna() >= 0).all().all()

    def test_ewma_smoothing(self, returns):
        from data.transforms import ewma
        smooth = ewma(returns, span=10)
        # EWMA should have smaller variance than raw
        assert smooth.std().mean() < returns.std().mean()

    def test_cross_sectional_zscore(self, returns):
        from data.transforms import cross_sectional_zscore
        z = cross_sectional_zscore(returns.iloc[-50:])
        # Z-scores should have mean ~0 per row
        row_means = z.mean(axis=1).dropna()
        assert abs(row_means.mean()) < 0.5

    def test_winsorize_clips(self, returns):
        from data.transforms import winsorize
        w = winsorize(returns, n_std=1.0)
        # Winsorized should have smaller range
        assert w.max().max() <= returns.max().max()

    def test_normalize_signal_range(self, returns):
        from data.transforms import normalize_signal
        n = normalize_signal(returns)
        assert n.abs().max().max() <= 1.0 + 1e-10


# ── Signal Tests ────────────────────────────────────────────────


class TestTrendFollowing:
    def test_signal_shape(self, prices, returns):
        from signals.trend_following import TrendFollowing
        tf = TrendFollowing()
        so = tf.generate(prices, returns)
        assert so.signals.shape == prices.shape

    def test_signal_range(self, prices, returns):
        from signals.trend_following import TrendFollowing
        tf = TrendFollowing()
        so = tf.generate(prices, returns)
        assert so.signals.abs().max().max() <= 1.0 + 1e-10

    def test_signal_name(self):
        from signals.trend_following import TrendFollowing
        assert TrendFollowing().name() == "trend_following"


class TestCarrySignal:
    def test_signal_shape(self, prices, returns):
        from signals.carry import CarrySignal
        cs = CarrySignal()
        so = cs.generate(prices, returns)
        # Carry uses pct_change which drops initial rows
        assert so.signals.shape[1] == prices.shape[1]

    def test_signal_range(self, prices, returns):
        from signals.carry import CarrySignal
        cs = CarrySignal()
        so = cs.generate(prices, returns)
        valid = so.signals.dropna()
        if not valid.empty:
            assert valid.abs().max().max() <= 1.0 + 1e-10


class TestValueSignal:
    def test_needs_long_history(self):
        """Value needs 5 years; short data should produce NaN."""
        from signals.value import ValueSignal
        prices = make_prices(n_days=100)
        returns = make_returns(prices)
        vs = ValueSignal()
        so = vs.generate(prices, returns)
        # Most values should be NaN with only 100 days
        assert so.signals.isna().mean().mean() > 0.5


class TestDefensiveSignal:
    def test_signal_shape(self, prices, returns):
        from signals.defensive import DefensiveSignal
        ds = DefensiveSignal()
        so = ds.generate(prices, returns)
        assert so.signals.shape[1] == prices.shape[1]

    def test_low_vol_gets_positive_signal(self):
        """Assets with lower vol should get higher (more positive) signal."""
        from signals.defensive import DefensiveSignal
        # Create 2 assets: one calm, one volatile
        dates = pd.bdate_range("2015-01-01", periods=300)
        rng = np.random.RandomState(42)
        prices = pd.DataFrame({
            "CALM": 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.005, 300))),
            "WILD": 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.030, 300))),
        }, index=dates)
        returns = prices.pct_change().dropna()
        ds = DefensiveSignal()
        so = ds.generate(prices, returns)
        # Last valid signal: CALM should be > WILD
        last = so.signals.dropna().iloc[-1]
        assert last["CALM"] > last["WILD"]


class TestVolRiskPremium:
    def test_fallback_without_vix(self, prices, returns):
        """Should work even without VIX data."""
        from signals.vol_risk_premium import VolRiskPremiumSignal
        vrp = VolRiskPremiumSignal()
        so = vrp.generate(prices, returns)
        assert so.metadata.get("fallback") is True

    def test_with_vix(self, prices, returns):
        from signals.vol_risk_premium import VolRiskPremiumSignal
        # Fake VIX
        vix = pd.Series(20.0 + np.random.randn(len(prices)) * 3,
                        index=prices.index)
        vrp = VolRiskPremiumSignal()
        so = vrp.generate(prices, returns, vix=vix)
        assert so.signals.shape[1] == prices.shape[1]


# ── Portfolio Tests ─────────────────────────────────────────────


class TestPositionSizer:
    def test_positions_capped(self, returns):
        from portfolio.position_sizer import size_positions
        signals = pd.DataFrame(1.0, index=returns.index, columns=returns.columns)
        positions = size_positions(signals, returns)
        assert positions.abs().max().max() <= 0.40 + 1e-10

    def test_gross_exposure_capped(self, returns):
        from portfolio.position_sizer import size_positions
        signals = pd.DataFrame(1.0, index=returns.index, columns=returns.columns)
        positions = size_positions(signals, returns)
        gross = positions.abs().sum(axis=1)
        assert gross.max() <= 3.0 + 1e-10


class TestStrategyCombiner:
    def test_combine_multiple_signals(self, prices, returns):
        from signals.trend_following import TrendFollowing
        from signals.defensive import DefensiveSignal
        from portfolio.strategy_combiner import combine_signals

        tf = TrendFollowing().generate(prices, returns)
        df = DefensiveSignal().generate(prices, returns)
        combined = combine_signals([tf, df], returns)
        assert combined.abs().max().max() <= 1.0 + 1e-10


class TestTransactionCosts:
    def test_costs_negative(self):
        from portfolio.transaction_costs import compute_transaction_costs
        positions = pd.DataFrame(
            np.random.randn(100, 3) * 0.05,
            index=pd.bdate_range("2020-01-01", periods=100),
            columns=["A", "B", "C"],
        )
        costs = compute_transaction_costs(positions)
        assert (costs <= 0).all()


# ── Risk Tests ──────────────────────────────────────────────────


class TestDrawdownBreaker:
    def test_reduces_positions_on_drawdown(self):
        from portfolio.risk_overlay import apply_drawdown_breaker
        dates = pd.bdate_range("2020-01-01", periods=100)
        positions = pd.DataFrame({"A": [0.05] * 100}, index=dates)
        # Equity curve with -20% drawdown (triggers HALF at -15%)
        equity = pd.Series(np.linspace(1.0, 0.80, 100), index=dates)
        result = apply_drawdown_breaker(positions, equity)
        # Positions should be reduced (scaled by 0.5)
        assert result["A"].iloc[-1] < positions["A"].iloc[-1]


class TestCovariance:
    def test_shrunk_covariance_symmetric(self, returns):
        from risk.covariance import shrunk_covariance
        cov = shrunk_covariance(returns)
        assert cov.shape == (returns.shape[1], returns.shape[1])
        # Should be approximately symmetric
        diff = (cov - cov.T).abs().max().max()
        assert diff < 1e-10


class TestDrawdownAnalysis:
    def test_find_drawdowns(self):
        from risk.drawdown import analyze_drawdowns
        dates = pd.bdate_range("2020-01-01", periods=200)
        # Create equity curve with a drawdown
        equity = pd.Series(
            np.concatenate([
                np.linspace(1.0, 1.2, 50),
                np.linspace(1.2, 0.9, 50),
                np.linspace(0.9, 1.3, 100),
            ]),
            index=dates,
        )
        events = analyze_drawdowns(equity)
        assert len(events) > 0
        assert events[0].depth < 0


class TestExposure:
    def test_exposure_decomposition(self):
        from risk.exposure import compute_exposures
        dates = pd.bdate_range("2020-01-01", periods=50)
        positions = pd.DataFrame({
            "SPY": [0.05] * 50,
            "TLT": [-0.03] * 50,
            "GLD": [0.02] * 50,
        }, index=dates)
        report = compute_exposures(positions)
        assert report.net_exposure.iloc[0] == pytest.approx(0.04)


# ── Overfitting Tests ──────────────────────────────────────────


class TestOverfittingDiagnostics:
    def test_deflated_sharpe_ratio(self):
        from analysis.overfitting_tests import deflated_sharpe_ratio
        dsr, p = deflated_sharpe_ratio(
            sharpe=1.5,
            n_observations=4000,
            n_strategies_tried=1,
        )
        # With 1 strategy tried, deflated ≈ observed
        assert dsr > 0

    def test_subsample_stability(self):
        from analysis.overfitting_tests import subsample_stability
        returns = pd.Series(
            np.random.RandomState(42).normal(0.0003, 0.01, 2520),
            index=pd.bdate_range("2010-01-01", periods=2520),
        )
        sharpes, std, min_s = subsample_stability(returns)
        assert len(sharpes) == 10
        assert std >= 0


# ── Backtest Engine Tests ──────────────────────────────────────


class TestBacktestEngine:
    def test_full_pipeline(self):
        """Smoke test: full pipeline with synthetic data."""
        from signals.trend_following import TrendFollowing
        from signals.defensive import DefensiveSignal
        from backtest.engine import run_backtest

        prices = make_prices(n_days=600, n_assets=5)
        returns = make_returns(prices)

        tf = TrendFollowing().generate(prices, returns)
        df = DefensiveSignal().generate(prices, returns)

        result = run_backtest([tf, df], returns)
        assert len(result.equity_curve) > 0
        assert result.equity_curve.iloc[0] == pytest.approx(1.0, abs=0.01)

    def test_metrics_computation(self):
        from signals.trend_following import TrendFollowing
        from signals.defensive import DefensiveSignal
        from backtest.engine import run_backtest
        from backtest.metrics import compute_metrics

        prices = make_prices(n_days=600, n_assets=5)
        returns = make_returns(prices)

        tf = TrendFollowing().generate(prices, returns)
        df = DefensiveSignal().generate(prices, returns)

        result = run_backtest([tf, df], returns)
        metrics = compute_metrics(result)
        assert isinstance(metrics.sharpe_ratio, float)
        assert isinstance(metrics.max_drawdown, float)


# ── Walk-Forward Tests ─────────────────────────────────────────


class TestWalkForward:
    def test_walk_forward_validation(self):
        from backtest.walk_forward import walk_forward_validate

        dates = pd.bdate_range("2010-01-01", periods=2520)
        daily_ret = pd.Series(
            np.random.RandomState(42).normal(0.0003, 0.01, 2520),
            index=dates,
        )
        positions = pd.DataFrame(
            np.random.RandomState(42).randn(2520, 3) * 0.05,
            index=dates,
            columns=["A", "B", "C"],
        )
        asset_ret = pd.DataFrame(
            np.random.RandomState(42).normal(0.0003, 0.01, (2520, 3)),
            index=dates,
            columns=["A", "B", "C"],
        )

        wf = walk_forward_validate(daily_ret, positions, asset_ret)
        assert len(wf.folds) > 0
        assert wf.sharpe_decay_ratio != 0

    def test_insufficient_data_raises(self):
        from backtest.walk_forward import walk_forward_validate
        dates = pd.bdate_range("2020-01-01", periods=100)
        with pytest.raises(ValueError, match="Not enough data"):
            walk_forward_validate(
                pd.Series(np.zeros(100), index=dates),
                pd.DataFrame(np.zeros((100, 2)), index=dates, columns=["A", "B"]),
                pd.DataFrame(np.zeros((100, 2)), index=dates, columns=["A", "B"]),
            )
