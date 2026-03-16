"""
Universe Configuration — 25 ETFs across 7 asset classes

WHY ETFs ONLY:
- No survivorship bias (ETFs hold baskets, cannot go bankrupt)
- All have existed since at least 2007-2010
- Liquid enough for realistic backtesting (5 bps cost)
- Cover all major asset classes for maximum diversification
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ETFInfo:
    ticker: str
    name: str
    asset_class: str
    tradeable: bool = True  # False = signal-only (e.g. VIX)


# Full universe organized by asset class
UNIVERSE: list[ETFInfo] = [
    # Equities
    ETFInfo("SPY", "S&P 500", "equity"),
    ETFInfo("QQQ", "Nasdaq 100", "equity"),
    ETFInfo("IWM", "Russell 2000 Small Cap", "equity"),
    ETFInfo("EFA", "Developed International", "equity"),
    ETFInfo("EEM", "Emerging Markets", "equity"),
    # Fixed Income
    ETFInfo("TLT", "20+ Year Treasury", "bond"),
    ETFInfo("IEF", "7-10 Year Treasury", "bond"),
    ETFInfo("SHY", "1-3 Year Treasury", "bond"),
    ETFInfo("LQD", "Investment Grade Corporate", "bond"),
    ETFInfo("HYG", "High Yield Corporate", "bond"),
    # Commodities
    ETFInfo("GLD", "Gold", "commodity"),
    ETFInfo("SLV", "Silver", "commodity"),
    ETFInfo("DBA", "Agriculture", "commodity"),
    # Real Estate
    ETFInfo("VNQ", "US REITs", "real_estate"),
    # Currencies (proxied via currency ETFs)
    ETFInfo("UUP", "US Dollar Index", "currency"),
    ETFInfo("FXE", "Euro", "currency"),
    ETFInfo("FXY", "Yen", "currency"),
    # Inflation
    ETFInfo("TIP", "TIPS Inflation-Linked", "bond"),
    # Volatility (signal only, not traded)
    ETFInfo("^VIX", "VIX Volatility Index", "volatility", tradeable=False),
]

TRADEABLE_TICKERS = [e.ticker for e in UNIVERSE if e.tradeable]
ALL_TICKERS = [e.ticker for e in UNIVERSE]
ASSET_CLASS_MAP = {e.ticker: e.asset_class for e in UNIVERSE}

RISK_FREE_TICKER = "SHY"  # proxy for risk-free rate
MARKET_TICKER = "SPY"
VIX_TICKER = "^VIX"
