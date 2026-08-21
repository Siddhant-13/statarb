"""
signals.py
----------
Spread z-scoring and the entry/exit state machine.

Convention used everywhere in this project:
    position = +1  ->  LONG the spread   (long 1 unit A, short beta units B)
    position = -1  ->  SHORT the spread  (short 1 unit A, long beta units B)
    position =  0  ->  flat

Entry/exit logic:
    z < -entry            -> go long the spread  (A is cheap relative to B)
    z > +entry            -> go short the spread
    |z| < exit            -> close (mean reversion achieved)
    |z| > stop            -> close (relationship may have broken down)

Timing: the position recorded on day t is decided from the z-score *observed*
on day t and earns the P&L of day t+1. The shift is applied in the backtester,
not here, so this module stays a pure signal generator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from pair_selection import build_spread


@dataclass
class SignalParams:
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    window: int = 20
    max_holding_days: Optional[int] = None  # optional time-based stop


def rolling_zscore(spread: pd.Series, window: int = 20) -> pd.Series:
    """Rolling z-score. Uses trailing mean/std only -- no centred windows,
    no full-sample mean. A full-sample z-score is look-ahead bias."""
    mu = spread.rolling(window, min_periods=window).mean()
    sd = spread.rolling(window, min_periods=window).std(ddof=1)
    z = (spread - mu) / sd.replace(0.0, np.nan)
    z.name = "zscore"
    return z


def generate_signals(
    price_a: pd.Series,
    price_b: pd.Series,
    beta: float,
    alpha: float = 0.0,
    params: Optional[SignalParams] = None,
) -> pd.DataFrame:
    """Return a frame with spread, zscore, position and event markers."""
    p = params or SignalParams()

    spread = build_spread(price_a, price_b, beta, alpha)
    z = rolling_zscore(spread, p.window)

    positions = np.zeros(len(z))
    events: List[str] = [""] * len(z)

    state = 0
    bars_held = 0

    zv = z.values
    for i in range(len(zv)):
        zi = zv[i]

        if np.isnan(zi):
            positions[i] = 0
            state, bars_held = 0, 0
            continue

        if state == 0:
            if zi < -p.entry_z:
                state, bars_held = 1, 0
                events[i] = "ENTRY_LONG"
            elif zi > p.entry_z:
                state, bars_held = -1, 0
                events[i] = "ENTRY_SHORT"
        else:
            bars_held += 1
            if abs(zi) >= p.stop_z:
                events[i] = "STOP"
                state, bars_held = 0, 0
            elif abs(zi) <= p.exit_z:
                events[i] = "EXIT"
                state, bars_held = 0, 0
            elif p.max_holding_days and bars_held >= p.max_holding_days:
                events[i] = "TIME_EXIT"
                state, bars_held = 0, 0

        positions[i] = state

    out = pd.DataFrame(
        {
            "price_a": price_a.reindex(spread.index),
            "price_b": price_b.reindex(spread.index),
            "spread": spread,
            "zscore": z,
            "position": positions,
            "event": events,
        },
        index=spread.index,
    )
    return out


def extract_trades(sig: pd.DataFrame) -> pd.DataFrame:
    """Collapse the position series into a per-trade table.

    P&L here is quoted in *spread points* (i.e. per 1 unit of leg A) and
    excludes costs -- the capital-weighted, cost-inclusive version lives in
    backtester.py. This table is for the Spread Analysis tab.
    """
    trades = []
    pos = sig["position"].values
    idx = sig.index
    spread = sig["spread"].values
    z = sig["zscore"].values
    ev = sig["event"].values

    open_i = None
    for i in range(len(pos)):
        prev = pos[i - 1] if i > 0 else 0
        cur = pos[i]
        if prev == 0 and cur != 0:
            open_i = i
        elif prev != 0 and cur == 0 and open_i is not None:
            direction = prev
            pnl = direction * (spread[i] - spread[open_i])
            trades.append(
                {
                    "entry_date": idx[open_i],
                    "exit_date": idx[i],
                    "direction": "LONG" if direction > 0 else "SHORT",
                    "entry_z": z[open_i],
                    "exit_z": z[i],
                    "holding_days": i - open_i,
                    "pnl_spread_points": pnl,
                    "exit_reason": ev[i] or "EXIT",
                }
            )
            open_i = None

    if open_i is not None:  # still open at end of sample
        direction = pos[open_i]
        trades.append(
            {
                "entry_date": idx[open_i],
                "exit_date": pd.NaT,
                "direction": "LONG" if direction > 0 else "SHORT",
                "entry_z": z[open_i],
                "exit_z": np.nan,
                "holding_days": len(pos) - 1 - open_i,
                "pnl_spread_points": direction * (spread[-1] - spread[open_i]),
                "exit_reason": "OPEN",
            }
        )

    return pd.DataFrame(trades)


def current_signal_state(sig: pd.DataFrame, near_threshold: float = 0.25) -> dict:
    """Snapshot for the live dashboard: where is this pair right now?"""
    last = sig.dropna(subset=["zscore"]).iloc[-1]
    return {
        "date": sig.dropna(subset=["zscore"]).index[-1],
        "zscore": float(last["zscore"]),
        "position": int(last["position"]),
        "spread": float(last["spread"]),
    }
