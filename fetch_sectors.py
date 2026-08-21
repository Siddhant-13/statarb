"""
fetch_sectors.py
----------------
One-time (resumable) script to attach sector labels to a list of NSE tickers.

Why this exists: the pair screen only tests within sector buckets, because
cross-sector cointegration usually has no economic story behind it -- and with
a 500-name universe, screening all pairs means ~125,000 hypothesis tests, which
is a fishing expedition no FDR correction can rescue you from. Bucketing keeps
the test count sane AND keeps an economic prior behind every pair.

Usage:
    python fetch_sectors.py --input nifty500.csv --output sectors.csv

    # resume after an interruption (it skips anything already done)
    python fetch_sectors.py --input nifty500.csv --output sectors.csv

    # retry only the ones that failed last time
    python fetch_sectors.py --input nifty500.csv --output sectors.csv --retry-unknown

Notes:
  * yfinance's .info endpoint is slow (~1-2s/ticker) and rate-limits. 500 names
    takes 15-25 minutes. The script checkpoints after every ticker, so you can
    kill it and restart without losing work.
  * Sectors are normalised into the buckets the screen actually uses -- yfinance
    returns US-GICS-flavoured labels that lump all Indian banks and NBFCs into
    "Financial Services", which is too coarse to be a useful bucket.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# yfinance returns broad GICS-style sectors. "Financial Services" covering both
# HDFCBANK and BAJFINANCE is too coarse -- a bank and an NBFC have different
# funding structures and rate sensitivities. Industry is used to split them.
# ---------------------------------------------------------------------------
INDUSTRY_OVERRIDES = {
    "banks": "Banks",
    "banks - regional": "Banks",
    "banks - diversified": "Banks",
    "credit services": "NBFC",
    "financial conglomerates": "NBFC",
    "asset management": "Financial Services",
    "capital markets": "Financial Services",
    "insurance": "Insurance",
    "insurance - life": "Insurance",
    "insurance - property & casualty": "Insurance",
    "insurance - diversified": "Insurance",
    "mortgage finance": "NBFC",
}

SECTOR_MAP = {
    "Technology": "IT",
    "Communication Services": "Telecom",
    "Consumer Defensive": "FMCG",
    "Consumer Cyclical": "Consumer Cyclical",
    "Healthcare": "Pharma",
    "Basic Materials": "Materials",
    "Industrials": "Industrials",
    "Energy": "Energy",
    "Utilities": "Utilities",
    "Real Estate": "Real Estate",
    "Financial Services": "Financial Services",
}


def normalise_ticker(t: str) -> str:
    """Accept 'RELIANCE', 'RELIANCE.NS', 'NSE:RELIANCE' -> 'RELIANCE.NS'."""
    t = str(t).strip().upper()
    for prefix in ("NSE:", "NSE-"):
        if t.startswith(prefix):
            t = t[len(prefix):]
    t = t.replace(" ", "")
    if not t:
        return ""
    if t.endswith(".NS") or t.endswith(".BO"):
        return t
    return f"{t}.NS"


def read_ticker_csv(path: str, column: Optional[str] = None) -> List[str]:
    """Read tickers from a CSV, guessing the column if not told which one.

    Handles the usual NSE download formats -- a 'Symbol' column, a 'Ticker'
    column, or a bare single-column list with no header.
    """
    df = pd.read_csv(path)

    if column and column in df.columns:
        col = column
    else:
        candidates = ["symbol", "ticker", "tickers", "symbols", "scrip",
                      "nse symbol", "nse_symbol", "code"]
        col = None
        for c in df.columns:
            if str(c).strip().lower() in candidates:
                col = c
                break
        if col is None:
            # Fall back to the first column that looks like ticker strings
            col = df.columns[0]
            print(f"  ! Could not identify a symbol column; using '{col}'.")
            print(f"    Columns found: {list(df.columns)}")
            print(f"    Pass --column NAME if that is wrong.")

    tickers = [normalise_ticker(t) for t in df[col].dropna().tolist()]
    seen, out = set(), []
    for t in tickers:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def classify(sector: Optional[str], industry: Optional[str]) -> str:
    """Map yfinance's sector/industry into a screen bucket."""
    ind = (industry or "").strip().lower()
    if ind in INDUSTRY_OVERRIDES:
        return INDUSTRY_OVERRIDES[ind]

    sec = (sector or "").strip()
    if not sec:
        return "Unknown"
    return SECTOR_MAP.get(sec, sec)


def load_existing(path: str) -> Dict[str, dict]:
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    if "ticker" not in df.columns:
        return {}
    return {r["ticker"]: r.to_dict() for _, r in df.iterrows()}


def save(rows: Dict[str, dict], path: str) -> None:
    df = pd.DataFrame(list(rows.values()))
    cols = [c for c in ["ticker", "bucket", "yf_sector", "yf_industry", "name"]
            if c in df.columns]
    df[cols].sort_values("ticker").to_csv(path, index=False)


def fetch_one(ticker: str, pause: float) -> dict:
    import yfinance as yf
    try:
        info = yf.Ticker(ticker).info or {}
        sector = info.get("sector")
        industry = info.get("industry")
        name = info.get("shortName") or info.get("longName") or ""
        return {
            "ticker": ticker,
            "bucket": classify(sector, industry),
            "yf_sector": sector or "",
            "yf_industry": industry or "",
            "name": name,
        }
    except Exception as e:
        return {"ticker": ticker, "bucket": "Unknown", "yf_sector": "",
                "yf_industry": "", "name": f"ERROR: {type(e).__name__}"}
    finally:
        if pause:
            time.sleep(pause)


def fetch_parallel(tickers: List[str], rows: Dict[str, dict], out_path: str,
                   workers: int, pause: float) -> None:
    """Fetch with a thread pool. yfinance's .info is network-bound, so threads
    help a lot -- 500 names drops from ~20 minutes to ~2-3.

    Kept modest by default: too many concurrent requests gets you rate-limited
    by Yahoo, which shows up as a wave of 'Unknown' results rather than an
    error. If you see that, lower --workers and re-run with --retry-unknown.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    done = 0
    total = len(tickers)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fetch_one, t, pause): t for t in tickers}
        try:
            for fut in as_completed(futures):
                t = futures[fut]
                try:
                    row = fut.result()
                except Exception as e:
                    row = {"ticker": t, "bucket": "Unknown", "yf_sector": "",
                           "yf_industry": "", "name": f"ERROR: {type(e).__name__}"}
                rows[t] = row
                done += 1
                flag = "" if row["bucket"] != "Unknown" else "  <-- unresolved"
                print(f"[{done}/{total}] {t:<20} {row['bucket']}{flag}")
                if done % 25 == 0:
                    save(rows, out_path)
        except KeyboardInterrupt:
            print("\nInterrupted -- saving what completed.")
            ex.shutdown(wait=False, cancel_futures=True)
            raise


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch sector labels for NSE tickers.")
    ap.add_argument("--input", required=True, help="CSV containing your tickers")
    ap.add_argument("--output", default="sectors.csv", help="where to write results")
    ap.add_argument("--column", default=None, help="name of the ticker column")
    ap.add_argument("--pause", type=float, default=0.0,
                    help="seconds each worker sleeps between requests "
                         "(raise if rate-limited)")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel requests. 8 is safe; above ~16 Yahoo starts "
                         "rate-limiting and you get 'Unknown' results back")
    ap.add_argument("--limit", type=int, default=None, help="only do the first N")
    ap.add_argument("--retry-unknown", action="store_true",
                    help="re-attempt tickers previously resolved as Unknown")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        return 1

    tickers = read_ticker_csv(args.input, args.column)
    if args.limit:
        tickers = tickers[: args.limit]
    print(f"Read {len(tickers)} unique tickers from {args.input}")

    rows = load_existing(args.output)
    if rows:
        print(f"Resuming: {len(rows)} already cached in {args.output}")

    todo = []
    for t in tickers:
        if t not in rows:
            todo.append(t)
        elif args.retry_unknown and rows[t].get("bucket") == "Unknown":
            todo.append(t)

    if not todo:
        print("Nothing to do -- everything already resolved.")
    else:
        est = len(todo) * 1.5 / max(1, args.workers) / 60
        print(f"Fetching {len(todo)} tickers with {args.workers} workers "
              f"(~{max(1, est):.0f} min). Ctrl-C is safe; progress is saved.\n")
        try:
            fetch_parallel(todo, rows, args.output, args.workers, args.pause)
        except KeyboardInterrupt:
            pass
        finally:
            save(rows, args.output)

    df = pd.DataFrame(list(rows.values()))
    print(f"\nWrote {len(df)} rows to {args.output}")

    counts = df["bucket"].value_counts()
    print("\nBucket sizes (pairs tested per bucket = n*(n-1)/2):")
    total_pairs = 0
    for bucket, n in counts.items():
        pairs = n * (n - 1) // 2
        if bucket != "Unknown":
            total_pairs += pairs
        note = "  [excluded from screen]" if bucket == "Unknown" else ""
        print(f"  {bucket:<24} {n:>4} names   {pairs:>6} pairs{note}")
    print(f"\n  Total tests the screen will run: {total_pairs:,}")

    n_unknown = int((df["bucket"] == "Unknown").sum())
    if n_unknown:
        print(f"\n  {n_unknown} tickers unresolved. Re-run with --retry-unknown, "
              f"or edit the 'bucket' column in {args.output} by hand.")
    return 0


if __name__ == "__main__":
    sys.exit(main())