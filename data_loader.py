"""
data_loader.py
--------------
yfinance data acquisition, local caching and cleaning for the NSE universe.

Design notes:
  * Prices are auto-adjusted (yfinance auto_adjust=True) so splits/bonuses are
    already handled in the series. Cointegration on unadjusted prices is
    meaningless -- a 1:5 split looks like a structural break.
  * Everything is cached to parquet keyed by (universe hash, start, end) so
    repeated Streamlit reruns do not hammer the API.
"""

from __future__ import annotations

import hashlib
import os
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
NIFTY_INDEX = "^NSEI"

# ----------------------------------------------------------------------------
# Universe: ~50 liquid NIFTY-100 names with sector buckets.
# Sector buckets matter -- screening every pair in a 50-name universe is 1225
# cointegration tests, and most cross-sector "cointegration" is spurious.
# ----------------------------------------------------------------------------
UNIVERSE: Dict[str, str] = {
    # Banks
    "HDFCBANK.NS": "Banks",
    "ICICIBANK.NS": "Banks",
    "AXISBANK.NS": "Banks",
    "KOTAKBANK.NS": "Banks",
    "SBIN.NS": "Banks",
    "INDUSINDBK.NS": "Banks",
    "BANKBARODA.NS": "Banks",
    "PNB.NS": "Banks",
    "IDFCFIRSTB.NS": "Banks",
    "FEDERALBNK.NS": "Banks",
    # NBFC / Financials
    "BAJFINANCE.NS": "NBFC",
    "BAJAJFINSV.NS": "NBFC",
    "SHRIRAMFIN.NS": "NBFC",
    "CHOLAFIN.NS": "NBFC",
    "MUTHOOTFINANCE.NS": "NBFC",
    "LICHSGFIN.NS": "NBFC",
    "SBICARD.NS": "NBFC",
    "HDFCLIFE.NS": "NBFC",
    "SBILIFE.NS": "NBFC",
    "ICICIGI.NS": "NBFC",
    # IT
    "TCS.NS": "IT",
    "INFY.NS": "IT",
    "WIPRO.NS": "IT",
    "HCLTECH.NS": "IT",
    "TECHM.NS": "IT",
    "LTIM.NS": "IT",
    "MPHASIS.NS": "IT",
    "PERSISTENT.NS": "IT",
    # FMCG
    "HINDUNILVR.NS": "FMCG",
    "ITC.NS": "FMCG",
    "NESTLEIND.NS": "FMCG",
    "BRITANNIA.NS": "FMCG",
    "DABUR.NS": "FMCG",
    "MARICO.NS": "FMCG",
    "GODREJCP.NS": "FMCG",
    "COLPAL.NS": "FMCG",
    # Auto
    "MARUTI.NS": "Auto",
    "M&M.NS": "Auto",
    "TATAMOTORS.NS": "Auto",
    "BAJAJ-AUTO.NS": "Auto",
    "HEROMOTOCO.NS": "Auto",
    "EICHERMOT.NS": "Auto",
    "TVSMOTOR.NS": "Auto",
    # Energy / Utilities
    "RELIANCE.NS": "Energy",
    "ONGC.NS": "Energy",
    "IOC.NS": "Energy",
    "BPCL.NS": "Energy",
    "NTPC.NS": "Energy",
    "POWERGRID.NS": "Energy",
    "TATAPOWER.NS": "Energy",
    # Metals / Cement
    "TATASTEEL.NS": "Metals",
    "JSWSTEEL.NS": "Metals",
    "HINDALCO.NS": "Metals",
    "VEDL.NS": "Metals",
    "ULTRACEMCO.NS": "Metals",
    "SHREECEM.NS": "Metals",
    "GRASIM.NS": "Metals",
    # Pharma
    "SUNPHARMA.NS": "Pharma",
    "CIPLA.NS": "Pharma",
    "DRREDDY.NS": "Pharma",
    "DIVISLAB.NS": "Pharma",
    "LUPIN.NS": "Pharma",
    "AUROPHARMA.NS": "Pharma",
    "TORNTPHARM.NS": "Pharma",
}


def _cache_key(tickers: List[str], start: str, end: str) -> str:
    raw = "|".join(sorted(tickers)) + f"|{start}|{end}"
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _cache_path(key: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"prices_{key}.parquet")


def default_window(years: int = 3) -> Tuple[str, str]:
    end = date.today()
    start = end - timedelta(days=int(365.25 * years))
    return start.isoformat(), end.isoformat()


def download_prices(
    tickers: List[str],
    start: str,
    end: str,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Download auto-adjusted daily closes. Returns wide DataFrame [date x ticker]."""
    key = _cache_key(tickers, start, end)
    path = _cache_path(key)

    if use_cache and os.path.exists(path):
        return pd.read_parquet(path)

    import yfinance as yf  # imported lazily so tests can run without network

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:  # single ticker
        prices = raw[["Close"]].copy()
        prices.columns = tickers

    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()

    try:
        prices.to_parquet(path)
    except Exception:
        prices.to_csv(path.replace(".parquet", ".csv"))

    return prices


def clean_prices(prices: pd.DataFrame, max_missing_pct: float = 0.05) -> pd.DataFrame:
    """Drop illiquid/delisted names, forward-fill small gaps, drop leading NaNs.

    A ticker is dropped if more than `max_missing_pct` of observations are
    missing over the sample -- that is usually a late listing, a suspension,
    or a delisting, none of which you want inside a cointegration screen.
    """
    prices = prices.copy()
    prices = prices.replace([np.inf, -np.inf], np.nan)

    missing = prices.isna().mean()
    keep = missing[missing <= max_missing_pct].index.tolist()
    dropped = sorted(set(prices.columns) - set(keep))
    prices = prices[keep]

    # Small internal gaps (exchange holidays, single-day halts) get ffilled.
    prices = prices.ffill(limit=5)
    prices = prices.dropna(how="any")

    # Non-positive prices break log transforms; guard against bad ticks.
    prices = prices.loc[:, (prices > 0).all()]

    prices.attrs["dropped_tickers"] = dropped
    return prices


def load_universe(
    tickers: Optional[List[str]] = None,
    years: int = 3,
    use_cache: bool = True,
    max_missing_pct: float = 0.05,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Convenience wrapper: download + clean the equity universe."""
    tickers = tickers or list(UNIVERSE.keys())
    start, end = default_window(years)
    prices = download_prices(tickers, start, end, use_cache=use_cache)
    prices = clean_prices(prices, max_missing_pct=max_missing_pct)
    sectors = {t: UNIVERSE.get(t, "Unknown") for t in prices.columns}
    return prices, sectors


def load_sectors_csv(path: str) -> Dict[str, str]:
    """Read the sectors.csv produced by fetch_sectors.py.

    Expected columns: 'ticker' and 'bucket'. Tickers left as 'Unknown' are
    dropped -- an "Unknown" bucket would silently become a junk-drawer sector
    where unrelated names get paired with each other.
    """
    df = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}
    tcol = cols.get("ticker") or cols.get("symbol") or df.columns[0]
    scol = cols.get("bucket") or cols.get("sector") or df.columns[1]

    out: Dict[str, str] = {}
    for _, r in df.iterrows():
        t = str(r[tcol]).strip().upper()
        if not t.endswith(".NS") and not t.endswith(".BO"):
            t = f"{t}.NS"
        bucket = str(r[scol]).strip()
        if bucket and bucket.lower() not in ("unknown", "nan", ""):
            out[t] = bucket
    return out


def bucket_report(sectors: Dict[str, str], min_bucket_size: int = 4) -> pd.DataFrame:
    """How many names, and how many hypothesis tests, per bucket.

    Buckets with fewer than `min_bucket_size` names produce too few pairs to be
    worth the multiple-testing cost -- and a 2-name bucket contributes exactly
    one test whose result you cannot distinguish from luck.
    """
    s = pd.Series(sectors)
    counts = s.value_counts()
    rows = []
    for bucket, n in counts.items():
        rows.append({
            "bucket": bucket,
            "n_names": int(n),
            "n_pairs": int(n * (n - 1) // 2),
            "usable": bool(n >= min_bucket_size),
        })
    df = pd.DataFrame(rows).sort_values("n_names", ascending=False)
    return df.reset_index(drop=True)


def load_universe_from_csv(
    tickers_csv: str,
    sectors_csv: Optional[str] = None,
    years: int = 3,
    use_cache: bool = True,
    max_missing_pct: float = 0.05,
    min_bucket_size: int = 4,
    max_tickers: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Load a custom universe (e.g. NIFTY 500) from CSV files.

    `tickers_csv` : any CSV with a symbol column.
    `sectors_csv` : output of fetch_sectors.py. If omitted, every name falls
                    into one bucket, which means the screen tests ALL pairs --
                    for 500 names that is ~125,000 tests. Strongly discouraged.
    """
    df = pd.read_csv(tickers_csv)
    candidates = ["symbol", "ticker", "tickers", "symbols", "scrip", "code"]
    tcol = None
    for c in df.columns:
        if str(c).strip().lower() in candidates:
            tcol = c
            break
    tcol = tcol or df.columns[0]

    tickers = []
    seen = set()
    for t in df[tcol].dropna():
        t = str(t).strip().upper().replace(" ", "")
        for p in ("NSE:", "NSE-"):
            if t.startswith(p):
                t = t[len(p):]
        if t and not t.endswith(".NS") and not t.endswith(".BO"):
            t = f"{t}.NS"
        if t and t not in seen:
            seen.add(t)
            tickers.append(t)

    if sectors_csv and os.path.exists(sectors_csv):
        sector_map = load_sectors_csv(sectors_csv)
        # Keep only names we have a real bucket for
        tickers = [t for t in tickers if t in sector_map]
        # Drop buckets too small to be meaningful
        rep = bucket_report({t: sector_map[t] for t in tickers}, min_bucket_size)
        good = set(rep[rep["usable"]]["bucket"])
        tickers = [t for t in tickers if sector_map[t] in good]
    else:
        sector_map = {t: "All" for t in tickers}

    if max_tickers:
        tickers = tickers[:max_tickers]

    start, end = default_window(years)
    prices = download_prices(tickers, start, end, use_cache=use_cache)
    prices = clean_prices(prices, max_missing_pct=max_missing_pct)
    sectors = {t: sector_map.get(t, "Unknown") for t in prices.columns}
    return prices, sectors


def load_index(years: int = 3, use_cache: bool = True) -> pd.Series:
    """NIFTY 50 close series, used as the regime-detection proxy."""
    start, end = default_window(years)
    df = download_prices([NIFTY_INDEX], start, end, use_cache=use_cache)
    s = df.iloc[:, 0].dropna()
    s.name = "NIFTY50"
    return s


# ----------------------------------------------------------------------------
# Synthetic fallback -- lets the app and the test-suite run with no network.
# ----------------------------------------------------------------------------
def synthetic_universe(n_days: int = 750, seed: int = 7) -> Tuple[pd.DataFrame, Dict[str, str], pd.Series]:
    """Generate a small synthetic universe containing genuinely cointegrated
    pairs plus independent random walks, for offline demo and unit testing."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)

    data: Dict[str, np.ndarray] = {}

    def rw(s0: float, vol: float) -> np.ndarray:
        return s0 * np.exp(np.cumsum(rng.normal(0, vol, n_days)))

    # Two cointegrated pairs: B = beta*A + OU noise
    for (a_name, b_name, beta, kappa, s0) in [
        ("SYNBANKA.NS", "SYNBANKB.NS", 0.80, 0.12, 900.0),
        ("SYNITA.NS", "SYNITB.NS", 1.60, 0.06, 1400.0),
    ]:
        a = rw(s0, 0.012)
        ou = np.zeros(n_days)
        for t in range(1, n_days):
            ou[t] = ou[t - 1] * (1 - kappa) + rng.normal(0, 8.0)
        data[a_name] = a
        data[b_name] = beta * a + ou + 50.0

    # Independent walks that should NOT pass the screen
    for i, name in enumerate(["SYNIND1.NS", "SYNIND2.NS", "SYNIND3.NS", "SYNIND4.NS"]):
        data[name] = rw(500 + 100 * i, 0.014)

    prices = pd.DataFrame(data, index=idx)
    sectors = {
        "SYNBANKA.NS": "Banks", "SYNBANKB.NS": "Banks",
        "SYNITA.NS": "IT", "SYNITB.NS": "IT",
        "SYNIND1.NS": "Banks", "SYNIND2.NS": "Banks",
        "SYNIND3.NS": "IT", "SYNIND4.NS": "IT",
    }

    # Index with two volatility regimes so the HMM has something to find
    vol = np.where((np.arange(n_days) % 300) < 90, 0.020, 0.007)
    index = pd.Series(
        20000 * np.exp(np.cumsum(rng.normal(0.0002, 1.0, n_days) * vol)),
        index=idx,
        name="NIFTY50",
    )
    return prices, sectors, index