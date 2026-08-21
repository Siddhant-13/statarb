"""
backtester.py
-------------
Walk-forward backtest engine.

The single most important design decision in this file is that pairs are
re-selected on a rolling basis using ONLY trailing data, then traded forward
out-of-sample until the next re-selection date:

    |<--- 504d training window --->|<-- 63d OOS trading -->|
                 (select pairs,             (trade them,
                  fit hedge ratios,          no peeking)
                  fit regime HMM)
                                   |<--- 504d training --->|<-- 63d OOS -->|

Selecting cointegrated pairs on the full sample and then "backtesting" over
that same sample is look-ahead bias, and it is why most pairs-trading backtests
show Sharpe ratios that never survive contact with live markets.

Other realism choices:
  * Positions are sized at ENTRY and held -- no daily rebalancing of open
    trades, which would generate unrealistic turnover and costs.
  * The signal observed on day t is executed at day t's close, and earns the
    P&L of day t+1. No same-bar fills.
  * Costs are charged on both legs, on both entry and exit.
  * The regime HMM is refit on trailing data only, and classified with an
    expanding window so no trade sees a regime label built from its own future.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from pair_selection import build_spread, dedupe_pairs, screen_pairs
from position_sizing import RiskBudget, spread_volatility
from position_sizing import size_positions
from regime import HIGH, LOW, fit_regimes, realized_vol
from signals import SignalParams, rolling_zscore


@dataclass
class BacktestConfig:
    lookback_days: int = 504          # 2y training window for selection
    reselect_every: int = 63          # re-select quarterly
    cost_per_leg: float = 0.0005      # 5 bps per leg per trade
    slippage_per_leg: float = 0.0003  # 3 bps
    signal: SignalParams = field(default_factory=SignalParams)
    budget: RiskBudget = field(default_factory=RiskBudget)
    max_pvalue: float = 0.05
    max_half_life: float = 60.0
    within_sector: bool = True
    fdr: Optional[float] = 0.10
    max_uses_per_stock: int = 2
    use_regime: bool = True
    vol_window: int = 20
    spread_vol_window: int = 60


@dataclass
class BacktestResult:
    daily: pd.DataFrame               # equity, pnl, gross_exposure, regime, n_open
    trades: pd.DataFrame
    selections: pd.DataFrame          # which pairs were live in which window
    regimes: pd.Series
    pnl_by_pair: pd.DataFrame
    config: BacktestConfig


def _round_trip_cost(notional: float, cfg: BacktestConfig) -> float:
    return abs(notional) * (cfg.cost_per_leg + cfg.slippage_per_leg)


def run_backtest(
    prices: pd.DataFrame,
    index: pd.Series,
    sectors: Optional[Dict[str, str]] = None,
    cfg: Optional[BacktestConfig] = None,
    progress_cb=None,
) -> BacktestResult:
    cfg = cfg or BacktestConfig()
    dates = prices.index
    n = len(dates)

    if n <= cfg.lookback_days + 20:
        raise ValueError(
            f"Need more than {cfg.lookback_days + 20} observations; got {n}."
        )

    equity = cfg.budget.total_capital
    daily_rows: List[dict] = []
    trade_rows: List[dict] = []
    selection_rows: List[dict] = []
    pnl_by_pair: Dict[pd.Timestamp, Dict[str, float]] = {}
    regime_track: Dict[pd.Timestamp, int] = {}

    open_pos: Dict[str, dict] = {}

    blocks = list(range(cfg.lookback_days, n - 1, cfg.reselect_every))

    for bi, start_i in enumerate(blocks):
        end_i = min(start_i + cfg.reselect_every, n - 1)
        train = prices.iloc[start_i - cfg.lookback_days: start_i]
        reselect_date = dates[start_i]

        # ---- 1. Select pairs on trailing data only -------------------------
        screened = screen_pairs(
            train,
            sectors,
            max_pvalue=cfg.max_pvalue,
            max_half_life=cfg.max_half_life,
            within_sector=cfg.within_sector,
            fdr=cfg.fdr,
        )
        if len(screened):
            screened = dedupe_pairs(screened, cfg.max_uses_per_stock)
            screened = screened.head(cfg.budget.max_open_pairs * 2)

        active_pairs = {
            f"{r.stock_a}/{r.stock_b}": {"a": r.stock_a, "b": r.stock_b,
                                         "beta": r.beta, "alpha": r.alpha,
                                         "half_life": r.half_life,
                                         "pvalue": r.pvalue}
            for r in screened.itertuples()
        } if len(screened) else {}

        for k, v in active_pairs.items():
            selection_rows.append({"reselect_date": reselect_date, "pair": k,
                                   "beta": v["beta"], "pvalue": v["pvalue"],
                                   "half_life": v["half_life"]})

        # ---- 2. Fit the regime model on trailing data only -----------------
        regime_series = None
        if cfg.use_regime:
            try:
                idx_train = index.loc[:dates[start_i - 1]]
                rmodel, _ = fit_regimes(idx_train, window=cfg.vol_window)
                vol_all = realized_vol(index.loc[:dates[end_i]], window=cfg.vol_window)
                # Expanding classification: state at t uses vol up to t only.
                states = {}
                block_dates = [d for d in dates[start_i:end_i + 1] if d in vol_all.index]
                for d in block_dates:
                    v_upto = vol_all.loc[:d].iloc[-250:]
                    states[d] = int(rmodel.predict(v_upto).iloc[-1])
                regime_series = pd.Series(states)
            except Exception:
                regime_series = None

        # ---- 3. Precompute signals for each pair over the block ------------
        warm = max(cfg.signal.window, cfg.spread_vol_window) * 3
        ext_start = max(0, start_i - warm)
        ext = prices.iloc[ext_start:end_i + 1]

        pair_data: Dict[str, dict] = {}
        for k, v in active_pairs.items():
            if v["a"] not in ext.columns or v["b"] not in ext.columns:
                continue
            spread = build_spread(ext[v["a"]], ext[v["b"]], v["beta"], v["alpha"])
            z = rolling_zscore(spread, cfg.signal.window)
            svol = spread_volatility(spread, cfg.spread_vol_window)
            pair_data[k] = {**v, "spread": spread, "z": z, "svol": svol}

        # ---- 4. Day-by-day walk forward ------------------------------------
        for i in range(start_i, end_i):
            t, t1 = dates[i], dates[i + 1]

            is_high = False
            if regime_series is not None and t in regime_series.index:
                is_high = regime_series.loc[t] == HIGH
            regime_track[t] = HIGH if is_high else LOW

            # --- 4a. Close positions whose signal says exit ---------------
            day_cost = 0.0
            for k in list(open_pos.keys()):
                pos = open_pos[k]
                pd_ = pair_data.get(k)

                # Pair dropped out of the selection at re-selection -> force close
                if pd_ is None or t not in pd_["z"].index or np.isnan(pd_["z"].loc[t]):
                    exit_reason = "DESELECTED"
                    should_close = True
                    zt = np.nan
                else:
                    zt = pd_["z"].loc[t]
                    should_close, exit_reason = False, ""
                    if abs(zt) >= cfg.signal.stop_z:
                        should_close, exit_reason = True, "STOP"
                    elif abs(zt) <= cfg.signal.exit_z:
                        should_close, exit_reason = True, "MEAN_REVERT"
                    elif (cfg.signal.max_holding_days
                          and (t - pos["entry_date"]).days >= cfg.signal.max_holding_days):
                        should_close, exit_reason = True, "TIME"

                if should_close:
                    pa, pb = prices[pos["a"]].loc[t], prices[pos["b"]].loc[t]
                    notional = pos["units"] * (abs(pa) + abs(pos["beta"] * pb))
                    c = _round_trip_cost(notional, cfg)
                    day_cost += c
                    gross_pnl = pos["cum_pnl"]
                    trade_rows.append({
                        "pair": k,
                        "entry_date": pos["entry_date"],
                        "exit_date": t,
                        "direction": "LONG" if pos["direction"] > 0 else "SHORT",
                        "entry_z": pos["entry_z"],
                        "exit_z": zt,
                        "holding_days": (t - pos["entry_date"]).days,
                        "units": pos["units"],
                        "gross_pnl": gross_pnl,
                        "costs": pos["entry_cost"] + c,
                        "net_pnl": gross_pnl - pos["entry_cost"] - c,
                        "regime_at_entry": pos["entry_regime"],
                        "exit_reason": exit_reason,
                    })
                    del open_pos[k]

            # --- 4b. Open new positions -----------------------------------
            candidates = []
            for k, pdta in pair_data.items():
                if k in open_pos:
                    continue
                if t not in pdta["z"].index:
                    continue
                zt = pdta["z"].loc[t]
                if np.isnan(zt):
                    continue
                direction = 0
                if zt < -cfg.signal.entry_z:
                    direction = 1
                elif zt > cfg.signal.entry_z:
                    direction = -1
                if direction != 0 and abs(zt) < cfg.signal.stop_z:
                    candidates.append((k, direction, zt))

            if candidates and not (cfg.use_regime and is_high
                                   and cfg.budget.pause_in_high_vol):
                room = cfg.budget.max_open_pairs - len(open_pos)
                if room > 0:
                    # Size across the pairs that would be live, then apply the
                    # resulting units only to the NEW entries (open trades are
                    # not resized -- that would create phantom turnover).
                    sizing_universe = {}
                    for k in list(open_pos.keys()) + [c[0] for c in candidates]:
                        pdta = pair_data.get(k)
                        if pdta is None or t not in pdta["svol"].index:
                            continue
                        sv = pdta["svol"].loc[t]
                        if not np.isfinite(sv) or sv <= 0:
                            continue
                        sizing_universe[k] = {
                            "spread_vol": float(sv),
                            "price_a": float(prices[pdta["a"]].loc[t]),
                            "price_b": float(prices[pdta["b"]].loc[t]),
                            "beta": pdta["beta"],
                        }
                    unit_map = size_positions(
                        sizing_universe, cfg.budget,
                        regime_is_high_vol=(cfg.use_regime and is_high),
                    )

                    # Strongest signals first
                    candidates.sort(key=lambda c: -abs(c[2]))
                    for k, direction, zt in candidates[:room]:
                        units = unit_map.get(k, 0.0)
                        if units <= 0:
                            continue
                        pdta = pair_data[k]
                        pa = float(prices[pdta["a"]].loc[t])
                        pb = float(prices[pdta["b"]].loc[t])
                        notional = units * (abs(pa) + abs(pdta["beta"] * pb))
                        c = _round_trip_cost(notional, cfg)
                        day_cost += c
                        open_pos[k] = {
                            "a": pdta["a"], "b": pdta["b"], "beta": pdta["beta"],
                            "direction": direction, "units": units,
                            "entry_date": t, "entry_z": zt,
                            "entry_cost": c, "cum_pnl": 0.0,
                            "entry_regime": "High Vol" if is_high else "Low Vol",
                        }

            # --- 4c. Mark to market over t -> t+1 -------------------------
            day_pnl = 0.0
            pnl_by_pair.setdefault(t1, {})
            gross_exposure = 0.0
            for k, pos in open_pos.items():
                da = prices[pos["a"]].loc[t1] - prices[pos["a"]].loc[t]
                db = prices[pos["b"]].loc[t1] - prices[pos["b"]].loc[t]
                pnl = pos["direction"] * pos["units"] * (da - pos["beta"] * db)
                pos["cum_pnl"] += pnl
                day_pnl += pnl
                pnl_by_pair[t1][k] = pnl
                gross_exposure += pos["units"] * (
                    abs(prices[pos["a"]].loc[t1])
                    + abs(pos["beta"] * prices[pos["b"]].loc[t1])
                )

            net = day_pnl - day_cost
            equity += net
            daily_rows.append({
                "date": t1,
                "gross_pnl": day_pnl,
                "costs": day_cost,
                "net_pnl": net,
                "equity": equity,
                "n_open": len(open_pos),
                "gross_exposure": gross_exposure,
                "regime": "High Vol" if is_high else "Low Vol",
            })

        if progress_cb:
            progress_cb((bi + 1) / len(blocks))

    daily = pd.DataFrame(daily_rows).set_index("date")
    daily["returns"] = daily["net_pnl"] / daily["equity"].shift(1).fillna(
        cfg.budget.total_capital
    )

    trades = pd.DataFrame(trade_rows)
    selections = pd.DataFrame(selection_rows)
    pnl_df = pd.DataFrame(pnl_by_pair).T.fillna(0.0) if pnl_by_pair else pd.DataFrame()
    regimes = pd.Series(regime_track, name="regime").sort_index()

    return BacktestResult(daily=daily, trades=trades, selections=selections,
                          regimes=regimes, pnl_by_pair=pnl_df, config=cfg)


def open_positions_snapshot(result: BacktestResult) -> pd.DataFrame:
    """Trades still open at the end of the sample (for the live dashboard)."""
    if result.trades.empty:
        return pd.DataFrame()
    return result.trades[result.trades["exit_date"].isna()]
