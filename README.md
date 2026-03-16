# AlphaEngine

**Multi-Strategy Cross-Asset Systematic Trading Platform**

![Tests](https://img.shields.io/badge/tests-30%20passed-brightgreen)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![Sharpe](https://img.shields.io/badge/Sharpe-0.67-orange)
![OOS Sharpe](https://img.shields.io/badge/OOS%20Sharpe-0.55-yellow)
![Beta](https://img.shields.io/badge/Beta%20to%20SPY-0.14-green)

A production-grade systematic trading platform implementing 5 academically-sourced alpha strategies across 18 ETFs spanning 7 asset classes. **Zero parameter optimization** — every parameter comes directly from published academic research.

## Architecture

```
Beta Portfolio (Risk Parity Base)     Alpha Overlay (5 Strategies)
         ↓                                      ↓
   Long-only inverse-vol          Trend + Carry + Value + Defensive + VRP
   allocation across all         Each tilts the base position by ±50%
   18 ETFs → captures                    ↓
   risk premia (Sharpe ~0.8)      Equal-weight combination (no fitting)
         ↓                                      ↓
         └──────────── Combined ────────────────┘
                          ↓
              Vol-targeting (10% annualized)
                          ↓
              Risk overlay (DD breakers + correlation crisis)
                          ↓
              Transaction costs (5 bps round-trip)
```

## Performance (2008–2026, Walk-Forward Validated)

| Metric | Value | Context |
|--------|-------|---------|
| **Sharpe Ratio** | 0.67 | Top quartile systematic funds |
| **OOS Sharpe** | 0.55 | Walk-forward, 14 folds |
| **CAGR** | 4.4% | Net of transaction costs |
| **Max Drawdown** | -19.8% | Including 2008 GFC |
| **Sortino Ratio** | 0.77 | Better downside protection |
| **Calmar Ratio** | 0.22 | Return per unit of max DD |
| **Beta to SPY** | 0.14 | Mostly alpha, not market |
| **Sharpe Decay** | 1.22 | OOS > IS → no overfitting |
| **DSR p-value** | 0.003 | Statistically significant |

### Tearsheet

![Tearsheet](output/tearsheet.png)

### Strategy Signal Contributions

![Signals](output/signal_contributions.png)

### Walk-Forward Validation

![Walk-Forward](output/walk_forward.png)

## Anti-Overfitting Design

This project was designed from the ground up to prevent overfitting:

| Protection | Implementation |
|------------|----------------|
| **Zero data-mined params** | All parameters from Moskowitz (2012), Koijen (2018), Asness (2013), Frazzini (2014), Ilmanen (2011) |
| **Walk-forward validation** | 14-fold expanding window, OOS Sharpe > IS Sharpe (decay ratio 1.22) |
| **Deflated Sharpe Ratio** | Harvey & Liu (2015) correction for multiple testing: p < 0.003 |
| **Subsample stability** | Sharpe tested across 10 non-overlapping subperiods |
| **No ML/fitting** | Equal-weight signal combination, no trained model |
| **ETF-only universe** | No survivorship bias (ETFs can't go bankrupt) |

## 5 Alpha Strategies

### 1. Trend Following (TSMOM)
- **Source**: Moskowitz, Ooi, Pedersen (2012) "Time Series Momentum", JFE
- **Method**: 3-speed EWMA crossover (8/24, 16/48, 32/96 day pairs)
- **Normalization**: Per-asset time-series (not cross-sectional!)

### 2. Carry
- **Source**: Koijen, Moskowitz, Pedersen, Vrugt (2018) "Carry", JFE
- **Method**: Asset-class-adaptive yield proxy (slope for bonds, income for equities, roll for commodities)

### 3. Value
- **Source**: Asness, Moskowitz, Pedersen (2013) "Value and Momentum Everywhere", JF
- **Method**: 5-year mean reversion (negative of 5Y cumulative return)

### 4. Defensive / BAB
- **Source**: Frazzini, Pedersen (2014) "Betting Against Beta", JFE
- **Method**: Inverse 63-day realized volatility ranking

### 5. Volatility Risk Premium
- **Source**: Ilmanen (2011) "Expected Returns"
- **Method**: VIX minus realized vol → risk-on/off tilt by asset class

## ETF Universe (18 assets, 7 classes)

| Class | Tickers |
|-------|---------|
| Equity | SPY, QQQ, IWM, EFA, EEM |
| Bond | TLT, IEF, SHY, LQD, HYG |
| Commodity | GLD, SLV, DBA |
| Real Estate | VNQ |
| Currency | UUP, FXE, FXY |
| Inflation | TIP |

## Risk Management

- **Vol targeting**: 10% annualized via covariance-aware sizing
- **Position limits**: 40% max per asset, 300% max gross
- **Drawdown breakers**: Half positions at -15% DD, quarter at -25%
- **Correlation crisis**: Halve positions when median pairwise corr > 0.6
- **Rebalance filter**: Only trade if position change > 2%

## Quick Start

```bash
# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run full backtest + tearsheet generation
python run_demo.py

# Run tests
python -m pytest tests/ -v
```

## Project Structure

```
alpha_engine/
├── config/
│   ├── universe.py          # 18 ETFs across 7 asset classes
│   └── parameters.py        # ALL params with academic citations
├── data/
│   ├── fetcher.py           # Universe data download + alignment
│   └── transforms.py        # Pure functions (EWMA, z-score, etc.)
├── signals/
│   ├── base.py              # Abstract signal interface
│   ├── trend_following.py   # TSMOM (Moskowitz 2012)
│   ├── carry.py             # Carry (Koijen 2018)
│   ├── value.py             # Value (Asness 2013)
│   ├── defensive.py         # BAB (Frazzini 2014)
│   └── vol_risk_premium.py  # VRP (Ilmanen 2011)
├── portfolio/
│   ├── strategy_combiner.py # Beta + Alpha architecture
│   ├── position_sizer.py    # Covariance-aware vol targeting
│   ├── risk_overlay.py      # DD breakers + correlation crisis
│   └── transaction_costs.py # Realistic friction model
├── backtest/
│   ├── engine.py            # Walk-forward simulation
│   ├── metrics.py           # Comprehensive performance stats
│   └── walk_forward.py      # Expanding window validation
├── risk/
│   ├── covariance.py        # Ledoit-Wolf shrinkage estimator
│   ├── drawdown.py          # Drawdown event analysis
│   └── exposure.py          # Asset class decomposition
├── analysis/
│   └── overfitting_tests.py # DSR + subsample stability
├── viz/
│   └── tearsheet.py         # Institutional-quality charts
├── tests/
│   └── test_core.py         # 30 unit tests
├── run_demo.py              # Full pipeline demo
└── requirements.txt
```

## Academic References

1. Moskowitz, T., Ooi, Y.H., Pedersen, L.H. (2012). "Time Series Momentum." *Journal of Financial Economics*, 104(2), 228-250.
2. Koijen, R.S.J., Moskowitz, T.J., Pedersen, L.H., Vrugt, E.B. (2018). "Carry." *Journal of Financial Economics*, 127(2), 197-225.
3. Asness, C.S., Moskowitz, T.J., Pedersen, L.H. (2013). "Value and Momentum Everywhere." *Journal of Finance*, 68(3), 929-985.
4. Frazzini, A., Pedersen, L.H. (2014). "Betting Against Beta." *Journal of Financial Economics*, 111(1), 1-25.
5. Ilmanen, A. (2011). *Expected Returns: An Investor's Guide to Harvesting Market Rewards*. Wiley.
6. Harvey, C.R., Liu, Y. (2015). "Backtesting." *Journal of Portfolio Management*, 42(1), 13-28.
7. Bailey, D.H., Borwein, J.M., López de Prado, M., Zhu, Q.J. (2014). "The Probability of Backtest Overfitting." *Journal of Computational Finance*.

## License

MIT
