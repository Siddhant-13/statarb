"""
Verification suite. Runs entirely offline on synthetic data with KNOWN
properties, so a failure here means the implementation is wrong -- not that
the market moved.

Run:  python tests/test_core.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from pair_selection import (build_spread, engle_granger, half_life,
                            hedge_ratio, screen_pairs)
from signals import SignalParams, extract_trades, generate_signals, rolling_zscore
from data_loader import synthetic_universe

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, condition, detail=""):
    results.append((PASS if condition else FAIL, name, detail))
    print(f"[{PASS if condition else FAIL}] {name}  {detail}")


# ---------------------------------------------------------------------------
# 1. Half-life recovers a KNOWN OU decay constant
# ---------------------------------------------------------------------------
def test_half_life_known_kappa():
    """A single path gives a noisy estimate, so average across 20 independent
    paths and check the estimator is unbiased. True half-life for the discrete
    AR(1) s_t = phi*s_{t-1} is ln(2)/-ln(phi)."""
    for kappa in [0.02, 0.05, 0.10, 0.20]:
        true = np.log(2) / -np.log(1 - kappa)
        ests = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            n = 4000
            s = np.zeros(n)
            for t in range(1, n):
                s[t] = s[t - 1] * (1 - kappa) + rng.normal(0, 1.0)
            ests.append(half_life(pd.Series(s)))
        est = float(np.mean(ests))
        err = abs(est - true) / true
        check(f"half_life unbiased at kappa={kappa}", err < 0.05,
              f"true={true:.1f}d mean_est={est:.1f}d err={err:.1%}")


# ---------------------------------------------------------------------------
# 2. Random walk => no mean reversion => infinite / very long half-life
# ---------------------------------------------------------------------------
def test_half_life_random_walk():
    rng = np.random.default_rng(1)
    s = np.cumsum(rng.normal(0, 1, 3000))
    hl = half_life(pd.Series(s))
    check("random walk has no tradeable half-life", hl > 200 or np.isinf(hl),
          f"est={hl:.1f}d")


# ---------------------------------------------------------------------------
# 3. Hedge ratio recovers a KNOWN beta
# ---------------------------------------------------------------------------
def test_hedge_ratio():
    rng = np.random.default_rng(2)
    n = 1500
    x = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))))
    true_beta, true_alpha = 1.85, 40.0
    y = true_alpha + true_beta * x + pd.Series(rng.normal(0, 3.0, n))
    beta, alpha = hedge_ratio(y, x)
    check("hedge ratio recovers beta", abs(beta - true_beta) < 0.05,
          f"true={true_beta} est={beta:.4f}")
    check("hedge ratio recovers alpha", abs(alpha - true_alpha) < 5.0,
          f"true={true_alpha} est={alpha:.2f}")


# ---------------------------------------------------------------------------
# 4. Engle-Granger separates cointegrated from independent series
# ---------------------------------------------------------------------------
def test_coint_discrimination():
    rng = np.random.default_rng(3)
    n = 1000
    a = 500 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    ou = np.zeros(n)
    for t in range(1, n):
        ou[t] = ou[t - 1] * 0.92 + rng.normal(0, 4.0)
    b = 0.7 * a + ou + 20

    p_coint = engle_granger(pd.Series(b), pd.Series(a))
    check("cointegrated pair passes EG at 5%", p_coint < 0.05, f"p={p_coint:.5f}")

    # A SINGLE independent pair will pass at 5% roughly 5% of the time -- that
    # is the definition of the test size, not a bug. So test the RATE across
    # many independent draws instead.
    false_pos = 0
    trials = 60
    for seed in range(trials):
        r = np.random.default_rng(100 + seed)
        c = 800 * np.exp(np.cumsum(r.normal(0, 0.012, 800)))
        d = 300 * np.exp(np.cumsum(r.normal(0, 0.012, 800)))
        if engle_granger(pd.Series(c), pd.Series(d)) < 0.05:
            false_pos += 1
    rate = false_pos / trials
    check("EG false-positive rate is near nominal 5%", rate < 0.15,
          f"observed={rate:.1%} over {trials} independent pairs "
          f"(this is why BH-FDR correction is applied in screen_pairs)")


def test_fdr_control():
    from pair_selection import benjamini_hochberg
    # All-null p-values, uniform: BH should reject almost nothing.
    rng = np.random.default_rng(11)
    nulls = rng.uniform(0, 1, 1000)
    keep = benjamini_hochberg(nulls, fdr=0.10)
    check("BH rejects ~nothing under the global null", keep.sum() <= 5,
          f"rejected={keep.sum()}/1000")
    # Inject strong signals -- BH must find them.
    mixed = np.concatenate([nulls[:950], np.full(50, 1e-6)])
    keep2 = benjamini_hochberg(mixed, fdr=0.10)
    check("BH recovers injected true signals", keep2.sum() >= 50,
          f"rejected={keep2.sum()} (50 true)")


# ---------------------------------------------------------------------------
# 5. Rolling z-score is trailing-only (no look-ahead)
# ---------------------------------------------------------------------------
def test_zscore_no_lookahead():
    rng = np.random.default_rng(4)
    s = pd.Series(rng.normal(0, 1, 300))
    z_full = rolling_zscore(s, 20)
    # Truncating the series must not change any earlier z value.
    z_trunc = rolling_zscore(s.iloc[:200], 20)
    same = np.allclose(z_full.iloc[:200].dropna().values,
                       z_trunc.dropna().values, equal_nan=True)
    check("rolling z-score uses trailing data only", same)

    # Manual check of the last value
    w = s.iloc[-20:]
    manual = (s.iloc[-1] - w.mean()) / w.std(ddof=1)
    check("z-score matches manual computation",
          abs(manual - z_full.iloc[-1]) < 1e-9,
          f"manual={manual:.6f} module={z_full.iloc[-1]:.6f}")


# ---------------------------------------------------------------------------
# 6. Signal state machine obeys its own rules
# ---------------------------------------------------------------------------
def test_signal_state_machine():
    # Hand-built z path: flat -> breach +2 -> revert to 0 -> breach -2 -> stop at -4
    z_path = [0, 0.5, 2.4, 1.8, 1.0, 0.2, -0.4, -2.5, -3.0, -4.5, -1.0, 0.0]
    n = len(z_path)
    idx = pd.bdate_range("2024-01-01", periods=n)
    # Construct A and B so that spread == desired path with window=1 z==spread
    b = pd.Series(np.full(n, 100.0), index=idx)
    a = pd.Series(np.array(z_path, dtype=float) + 100.0, index=idx)

    sig = generate_signals(a, b, beta=1.0, alpha=0.0,
                           params=SignalParams(window=3, entry_z=2.0,
                                               exit_z=0.5, stop_z=4.0))
    # Recompute expected states directly from the realised z-score
    z = sig["zscore"].values
    pos = sig["position"].values
    ok = True
    state = 0
    for i in range(n):
        if np.isnan(z[i]):
            state = 0
        elif state == 0:
            if z[i] < -2.0:
                state = 1
            elif z[i] > 2.0:
                state = -1
        else:
            if abs(z[i]) >= 4.0 or abs(z[i]) <= 0.5:
                state = 0
        if pos[i] != state:
            ok = False
    check("state machine matches spec on hand-built path", ok)
    check("no position taken before window fills",
          (sig["position"][sig["zscore"].isna()] == 0).all())


# ---------------------------------------------------------------------------
# 7. A profitable-by-construction spread produces positive spread-point P&L
# ---------------------------------------------------------------------------
def test_signals_on_ou_spread():
    rng = np.random.default_rng(5)
    n = 2000
    ou = np.zeros(n)
    for t in range(1, n):
        ou[t] = ou[t - 1] * 0.95 + rng.normal(0, 2.0)
    idx = pd.bdate_range("2018-01-01", periods=n)
    b = pd.Series(np.full(n, 500.0), index=idx)
    a = pd.Series(500.0 + ou, index=idx)

    sig = generate_signals(a, b, beta=1.0, alpha=0.0, params=SignalParams(window=20))
    trades = extract_trades(sig)
    total = trades["pnl_spread_points"].sum()
    win_rate = (trades["pnl_spread_points"] > 0).mean()
    check("mean-reverting spread yields positive gross P&L", total > 0,
          f"n_trades={len(trades)} total={total:.1f} win_rate={win_rate:.1%}")


# ---------------------------------------------------------------------------
# 8. End-to-end screen finds the planted pairs and rejects the noise
# ---------------------------------------------------------------------------
def test_screen_end_to_end():
    prices, sectors, _ = synthetic_universe(n_days=750, seed=7)
    df = screen_pairs(prices, sectors, max_pvalue=0.05, max_half_life=60,
                      within_sector=True)
    found = set(df["pair"])
    planted_ok = any("SYNBANKA" in p and "SYNBANKB" in p for p in found)
    check("screen recovers planted cointegrated pair", planted_ok,
          f"found={list(found)}")
    junk = [p for p in found if "IND" in p]
    check("screen rejects independent random walks", len(junk) == 0,
          f"false positives={junk}")
    if len(df):
        check("half-lives within tradeable band",
              df["half_life"].between(1, 60).all(),
              f"range={df['half_life'].min():.1f}-{df['half_life'].max():.1f}d")




# ---------------------------------------------------------------------------
# 9. CSV universe plumbing: ticker normalisation and bucket sizing
# ---------------------------------------------------------------------------
def test_csv_universe():
    import tempfile
    from data_loader import bucket_report, load_sectors_csv
    from fetch_sectors import classify, normalise_ticker, read_ticker_csv

    check("ticker normalisation handles NSE formats",
          [normalise_ticker(x) for x in ["RELIANCE", "NSE:TCS", " infy ", "SBIN.NS"]]
          == ["RELIANCE.NS", "TCS.NS", "INFY.NS", "SBIN.NS"])

    check("banks and NBFCs land in different buckets",
          classify("Financial Services", "Banks - Regional") == "Banks"
          and classify("Financial Services", "Credit Services") == "NBFC",
          "yfinance lumps both into 'Financial Services'")

    d = tempfile.mkdtemp()
    tpath = os.path.join(d, "t.csv")
    spath = os.path.join(d, "s.csv")
    pd.DataFrame({"Company": ["A"] * 6,
                  "Symbol": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]}).to_csv(tpath, index=False)
    check("reads symbol column out of an NSE-style CSV",
          read_ticker_csv(tpath) == ["AAA.NS", "BBB.NS", "CCC.NS",
                                     "DDD.NS", "EEE.NS", "FFF.NS"])

    pd.DataFrame({
        "ticker": ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
        "bucket": ["Banks", "Banks", "Banks", "Banks", "IT", "Unknown"],
    }).to_csv(spath, index=False)
    sm = load_sectors_csv(spath)
    check("Unknown-bucket tickers are dropped", "FFF.NS" not in sm and len(sm) == 5,
          f"kept={sorted(sm)}")

    rep = bucket_report(sm, min_bucket_size=4)
    banks = rep[rep["bucket"] == "Banks"].iloc[0]
    it = rep[rep["bucket"] == "IT"].iloc[0]
    check("pair count per bucket is n(n-1)/2", int(banks["n_pairs"]) == 6,
          f"4 names -> {int(banks['n_pairs'])} pairs")
    check("undersized buckets flagged unusable",
          bool(banks["usable"]) and not bool(it["usable"]),
          "Banks(4)=usable, IT(1)=dropped")


if __name__ == "__main__":
    test_half_life_known_kappa()
    test_half_life_random_walk()
    test_hedge_ratio()
    test_coint_discrimination()
    test_fdr_control()
    test_zscore_no_lookahead()
    test_signal_state_machine()
    test_signals_on_ou_spread()
    test_screen_end_to_end()
    test_csv_universe()

    n_fail = sum(1 for r in results if r[0] == FAIL)
    print("\n" + "=" * 60)
    print(f"{len(results) - n_fail}/{len(results)} checks passed")
    sys.exit(1 if n_fail else 0)