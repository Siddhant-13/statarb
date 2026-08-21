"""
pair_selection.py
-----------------
Cointegration-based pair discovery.

Why not correlation: two stocks can be 0.95 correlated in *returns* and still
have a spread that wanders off forever (both are I(1), the spread is I(1)).
Pairs trading needs the *level* spread to be stationary, which is exactly what
the Engle-Granger test checks.

Pipeline:
  1. Engle-Granger two-step test on every within-sector pair.
  2. Keep p-value < 0.05.
  3. Estimate the mean-reversion half-life from an Ornstein-Uhlenbeck
     approximation. Discard anything slower than `max_half_life` days --
     a stationary spread with a 200-day half-life is untradeable.
  4. Rank on a blend of cointegration strength and speed of reversion.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


# ----------------------------------------------------------------------------
# Core estimators
# ----------------------------------------------------------------------------
def hedge_ratio(y: pd.Series, x: pd.Series) -> Tuple[float, float]:
    """OLS of y on x with an intercept.

    Returns (beta, alpha) where the cointegrating relationship is
        y_t = alpha + beta * x_t + spread_t
    so the tradeable spread is y - beta*x - alpha (long 1 unit y, short beta x).
    """
    y, x = _align(y, x)
    X = sm.add_constant(x.values)
    res = sm.OLS(y.values, X).fit()
    alpha, beta = float(res.params[0]), float(res.params[1])
    return beta, alpha


def half_life(spread: pd.Series) -> float:
    """Ornstein-Uhlenbeck half-life of mean reversion, in trading days.

    Discretised OU:   ds_t = -kappa * s_{t-1} * dt + sigma * dW
    Regress ds_t on s_{t-1} with a constant; the slope b estimates phi - 1,
    where phi is the AR(1) persistence coefficient.

    The textbook shortcut is half-life = -ln(2)/b, which is the continuous-time
    limit. The exact discrete solution of phi^h = 1/2 is

        half-life = ln(2) / -ln(1 + b)

    and the two diverge materially for fast reversion (at b = -0.20 the
    shortcut overstates the half-life by ~12%). The exact form is used here.

    Returns np.inf if b >= 0 (no mean reversion) or b <= -1 (anti-persistent
    oscillation, which is not a tradeable OU process).
    """
    s = pd.Series(spread).dropna()
    if len(s) < 30:
        return float("inf")

    lag = s.shift(1).dropna()
    delta = (s - s.shift(1)).dropna()
    lag, delta = _align(lag, delta)

    X = sm.add_constant(lag.values)
    b = float(sm.OLS(delta.values, X).fit().params[1])

    if b >= 0 or b <= -1 or np.isclose(b, 0.0):
        return float("inf")
    return float(np.log(2.0) / -np.log(1.0 + b))


def engle_granger(y: pd.Series, x: pd.Series) -> float:
    """Engle-Granger cointegration p-value (lower = stronger evidence)."""
    y, x = _align(y, x)
    if len(y) < 60:
        return 1.0
    try:
        _, pvalue, _ = coint(y.values, x.values, trend="c", autolag="aic")
        return float(pvalue)
    except Exception:
        return 1.0


def _align(a: pd.Series, b: pd.Series) -> Tuple[pd.Series, pd.Series]:
    df = pd.concat([a, b], axis=1).dropna()
    return df.iloc[:, 0], df.iloc[:, 1]


# ----------------------------------------------------------------------------
# Screening
# ----------------------------------------------------------------------------
@dataclass
class Pair:
    stock_a: str          # the dependent leg (long 1 unit)
    stock_b: str          # the independent leg (short `beta` units)
    pvalue: float
    beta: float
    alpha: float
    half_life: float
    sector: str
    score: float = np.nan

    def key(self) -> str:
        return f"{self.stock_a} / {self.stock_b}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pair"] = self.key()
        return d


def _candidate_pairs(
    tickers: Sequence[str],
    sectors: Optional[Dict[str, str]],
    within_sector: bool,
) -> List[Tuple[str, str, str]]:
    out: List[Tuple[str, str, str]] = []
    for a, b in itertools.combinations(sorted(tickers), 2):
        sa = sectors.get(a, "Unknown") if sectors else "Unknown"
        sb = sectors.get(b, "Unknown") if sectors else "Unknown"
        if within_sector and sectors is not None and sa != sb:
            continue
        out.append((a, b, sa if sa == sb else f"{sa}/{sb}"))
    return out


def benjamini_hochberg(pvalues: np.ndarray, fdr: float = 0.10) -> np.ndarray:
    """Benjamini-Hochberg step-up procedure. Returns a boolean keep-mask.

    Why this is here: screening a 50-name universe means ~1,200 hypothesis
    tests. At a naive 5% threshold you expect ~60 pairs to look cointegrated
    purely by chance. Controlling the false discovery rate is the difference
    between a real screen and a data-mining exercise.
    """
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = fdr * (np.arange(1, n + 1) / n)
    passed = ranked <= thresholds
    keep = np.zeros(n, dtype=bool)
    if passed.any():
        cutoff = np.max(np.where(passed)[0])
        keep[order[: cutoff + 1]] = True
    return keep


def screen_pairs(
    prices: pd.DataFrame,
    sectors: Optional[Dict[str, str]] = None,
    max_pvalue: float = 0.05,
    max_half_life: float = 60.0,
    min_half_life: float = 1.0,
    within_sector: bool = True,
    pvalue_weight: float = 0.5,
    top_n: Optional[int] = None,
    fdr: Optional[float] = 0.10,
) -> pd.DataFrame:
    """Run the full screen over `prices` and return a ranked DataFrame.

    IMPORTANT: only ever pass *trailing* data here. Screening on the full
    sample and then backtesting over the same sample is look-ahead bias and is
    the single most common way pairs backtests get faked.

    Set `fdr=None` to disable multiple-testing correction (not recommended).
    """
    prices = prices.dropna(axis=1, how="all")
    results: List[Pair] = []
    all_pvalues: List[float] = []

    for a, b, sector in _candidate_pairs(prices.columns, sectors, within_sector):
        ya, yb = prices[a], prices[b]

        # Engle-Granger is not symmetric -- test both directions, keep the
        # stronger one, and use that direction for the hedge regression.
        p_ab = engle_granger(ya, yb)
        p_ba = engle_granger(yb, ya)
        if p_ab <= p_ba:
            dep, ind, pval = a, b, p_ab
        else:
            dep, ind, pval = b, a, p_ba

        all_pvalues.append(pval)
        if pval > max_pvalue:
            continue

        beta, alpha = hedge_ratio(prices[dep], prices[ind])
        if beta <= 0:
            # Negative hedge ratio means you'd be long both legs -- that is a
            # directional bet, not a market-neutral spread. Skip.
            continue

        spread = build_spread(prices[dep], prices[ind], beta, alpha)
        hl = half_life(spread)
        if not (min_half_life <= hl <= max_half_life):
            continue

        results.append(
            Pair(stock_a=dep, stock_b=ind, pvalue=pval, beta=beta,
                 alpha=alpha, half_life=hl, sector=sector)
        )

    if not results:
        return pd.DataFrame(
            columns=["pair", "stock_a", "stock_b", "sector", "pvalue",
                     "beta", "alpha", "half_life", "score"]
        )

    df = pd.DataFrame([r.to_dict() for r in results])

    # Multiple-testing control across the *entire* set of tests performed,
    # not just the ones that survived the raw threshold.
    if fdr is not None and len(all_pvalues) > 1:
        keep_mask = benjamini_hochberg(np.array(all_pvalues), fdr=fdr)
        bh_cutoff = np.array(all_pvalues)[keep_mask].max() if keep_mask.any() else 0.0
        df["bh_pass"] = df["pvalue"] <= bh_cutoff
        df = df[df["bh_pass"]].drop(columns=["bh_pass"])
        if df.empty:
            return pd.DataFrame(
                columns=["pair", "stock_a", "stock_b", "sector", "pvalue",
                         "beta", "alpha", "half_life", "score"]
            )

    # Composite score: percentile rank on p-value (lower better) blended with
    # percentile rank on half-life (shorter better). 0 = best.
    df["score"] = (
        pvalue_weight * df["pvalue"].rank(pct=True)
        + (1 - pvalue_weight) * df["half_life"].rank(pct=True)
    )
    df = df.sort_values("score").reset_index(drop=True)

    df = df[["pair", "stock_a", "stock_b", "sector", "pvalue",
             "beta", "alpha", "half_life", "score"]]
    return df.head(top_n) if top_n else df


def build_spread(
    a: pd.Series, b: pd.Series, beta: float, alpha: float = 0.0
) -> pd.Series:
    """spread_t = A_t - beta * B_t - alpha (mean-zero by construction in-sample)."""
    df = pd.concat([a, b], axis=1).dropna()
    s = df.iloc[:, 0] - beta * df.iloc[:, 1] - alpha
    s.name = "spread"
    return s


def dedupe_pairs(df: pd.DataFrame, max_uses_per_stock: int = 2) -> pd.DataFrame:
    """Limit how many times a single ticker can appear across selected pairs.

    Without this, one dominant stock ends up in six 'different' pairs and your
    portfolio is far less diversified than the pair count suggests.
    """
    counts: Dict[str, int] = {}
    keep = []
    for _, row in df.iterrows():
        a, b = row["stock_a"], row["stock_b"]
        if counts.get(a, 0) >= max_uses_per_stock or counts.get(b, 0) >= max_uses_per_stock:
            continue
        counts[a] = counts.get(a, 0) + 1
        counts[b] = counts.get(b, 0) + 1
        keep.append(row)
    return pd.DataFrame(keep).reset_index(drop=True) if keep else df.head(0)
