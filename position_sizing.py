"""
position_sizing.py
------------------
Inverse-volatility (risk-parity) sizing across active pairs, plus a
portfolio-level risk budget.

The point: equal *rupee* allocation across pairs is not equal *risk*. A spread
with 3x the volatility of another contributes ~3x the portfolio variance for
the same notional. Sizing each pair inversely to its own spread volatility
equalises the marginal risk contribution, which is what "market neutral"
actually requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class RiskBudget:
    total_capital: float = 10_000_000.0   # INR 1 crore
    max_open_pairs: int = 8
    max_alloc_per_pair: float = 0.20      # fraction of total capital, gross
    target_daily_vol: float = 0.0035      # ~5.5% annualised portfolio target
    high_vol_multiplier: float = 0.50     # size cut applied in high-vol regime
    pause_in_high_vol: bool = False       # if True, block new entries entirely


def spread_volatility(spread: pd.Series, window: int = 60) -> pd.Series:
    """Rolling standard deviation of daily spread changes (in spread points)."""
    d = spread.diff()
    return d.rolling(window, min_periods=max(20, window // 3)).std(ddof=1)


def inverse_vol_weights(
    spread_vols: Dict[str, float],
    max_alloc_per_pair: float = 0.20,
) -> Dict[str, float]:
    """Weights proportional to 1/sigma, normalised to sum to 1, then capped.

    After capping, the excess is redistributed to the uncapped names so the
    weights still sum to 1 (up to the point where every name is capped).
    """
    valid = {k: v for k, v in spread_vols.items() if v and np.isfinite(v) and v > 0}
    if not valid:
        return {k: 0.0 for k in spread_vols}

    raw = {k: 1.0 / v for k, v in valid.items()}
    total = sum(raw.values())
    w = {k: v / total for k, v in raw.items()}

    # Iterative cap-and-redistribute
    for _ in range(10):
        over = {k: v for k, v in w.items() if v > max_alloc_per_pair}
        if not over:
            break
        excess = sum(v - max_alloc_per_pair for v in over.values())
        under = [k for k in w if k not in over]
        if not under:
            w = {k: max_alloc_per_pair for k in w}
            break
        under_total = sum(w[k] for k in under)
        for k in over:
            w[k] = max_alloc_per_pair
        for k in under:
            w[k] += excess * (w[k] / under_total) if under_total > 0 else excess / len(under)

    out = {k: 0.0 for k in spread_vols}
    out.update(w)
    return out


def size_positions(
    active: Dict[str, dict],
    budget: RiskBudget,
    regime_is_high_vol: bool,
) -> Dict[str, float]:
    """Convert active pair state into capital allocations per pair.

    `active` maps pair_key -> {
        'spread_vol': float,   # daily sigma of spread changes, in points
        'price_a': float,
        'price_b': float,
        'beta': float,
    }

    Returns pair_key -> number of UNITS of leg A to hold (leg B is beta * that,
    opposite sign). Sign is applied by the caller from the signal.
    """
    if not active:
        return {}

    # Enforce max simultaneous pairs by keeping the lowest-vol (most stable) ones
    if len(active) > budget.max_open_pairs:
        ranked = sorted(active.items(), key=lambda kv: kv[1].get("spread_vol", np.inf))
        active = dict(ranked[: budget.max_open_pairs])

    vols = {k: v.get("spread_vol", np.nan) for k, v in active.items()}
    weights = inverse_vol_weights(vols, budget.max_alloc_per_pair)

    regime_mult = budget.high_vol_multiplier if regime_is_high_vol else 1.0

    units: Dict[str, float] = {}
    for k, info in active.items():
        capital = budget.total_capital * weights.get(k, 0.0) * regime_mult
        # Gross notional per 1 unit of the spread = |A| + |beta * B|
        gross_per_unit = abs(info["price_a"]) + abs(info["beta"] * info["price_b"])
        units[k] = capital / gross_per_unit if gross_per_unit > 0 else 0.0
    return units


def realised_risk_contribution(
    pnl_by_pair: pd.DataFrame,
) -> pd.Series:
    """Ex-post check that sizing worked: each pair's share of total portfolio
    P&L variance. If sizing is doing its job these should be roughly equal."""
    cov = pnl_by_pair.cov()
    w = np.ones(len(cov)) / len(cov)
    port_var = float(w @ cov.values @ w)
    if port_var <= 0:
        return pd.Series(0.0, index=cov.index)
    contrib = (cov.values @ w) * w / port_var
    return pd.Series(contrib, index=cov.index).sort_values(ascending=False)
