"""
metrics.py
----------
Performance analytics. All ratios are computed from daily net returns and
annualised with 252 trading days.

Note on Sharpe for a market-neutral book: the relevant risk-free rate is the
financing rate on the cash, and since the strategy is (roughly) self-financing
the default rf here is 0. Set `rf` explicitly if you want the excess-return
version -- with Indian repo rates around 6%, that is not a trivial adjustment
and it is the kind of thing an interviewer will ask about.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _clean(returns: pd.Series) -> pd.Series:
    return pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna()


def total_return(equity: pd.Series) -> float:
    e = equity.dropna()
    return float(e.iloc[-1] / e.iloc[0] - 1) if len(e) > 1 else 0.0


def annualised_return(equity: pd.Series) -> float:
    e = equity.dropna()
    if len(e) < 2:
        return 0.0
    years = len(e) / TRADING_DAYS
    if years <= 0 or e.iloc[0] <= 0:
        return 0.0
    return float((e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1)


def annualised_vol(returns: pd.Series) -> float:
    r = _clean(returns)
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(r) > 1 else 0.0


def sharpe_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    r = _clean(returns) - rf / TRADING_DAYS
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, rf: float = 0.0) -> float:
    r = _clean(returns) - rf / TRADING_DAYS
    downside = r[r < 0]
    if len(downside) < 2 or downside.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / downside.std(ddof=1) * np.sqrt(TRADING_DAYS))


def drawdown_series(equity: pd.Series) -> pd.Series:
    e = equity.dropna()
    peak = e.cummax()
    return e / peak - 1.0


def max_drawdown(equity: pd.Series) -> float:
    dd = drawdown_series(equity)
    return float(dd.min()) if len(dd) else 0.0


def drawdown_duration(equity: pd.Series) -> Dict[str, object]:
    """Longest peak-to-recovery stretch, in trading days."""
    e = equity.dropna()
    if e.empty:
        return {"max_duration_days": 0, "start": None, "end": None, "in_drawdown_now": False}

    peak = e.cummax()
    under = e < peak
    longest, cur, best_start, cur_start, best_end = 0, 0, None, None, None

    for dt, flag in under.items():
        if flag:
            if cur == 0:
                cur_start = dt
            cur += 1
            if cur > longest:
                longest, best_start, best_end = cur, cur_start, dt
        else:
            cur = 0

    return {
        "max_duration_days": int(longest),
        "start": best_start,
        "end": best_end,
        "in_drawdown_now": bool(under.iloc[-1]),
    }


def calmar_ratio(equity: pd.Series) -> float:
    mdd = abs(max_drawdown(equity))
    return float(annualised_return(equity) / mdd) if mdd > 0 else 0.0


def trade_stats(trades: pd.DataFrame) -> Dict[str, float]:
    if trades is None or trades.empty:
        return {"n_trades": 0, "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
                "profit_factor": 0.0, "avg_holding_days": 0.0, "n_pairs": 0,
                "total_costs": 0.0, "pct_stopped": 0.0}

    closed = trades.dropna(subset=["exit_date"]) if "exit_date" in trades else trades
    pnl = closed["net_pnl"]
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]

    return {
        "n_trades": int(len(closed)),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else 0.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else np.inf,
        "avg_holding_days": float(closed["holding_days"].mean()) if len(closed) else 0.0,
        "n_pairs": int(closed["pair"].nunique()) if "pair" in closed else 0,
        "total_costs": float(closed["costs"].sum()) if "costs" in closed else 0.0,
        "pct_stopped": float((closed["exit_reason"] == "STOP").mean())
        if "exit_reason" in closed else 0.0,
    }


def summary(daily: pd.DataFrame, trades: pd.DataFrame, rf: float = 0.0) -> Dict[str, float]:
    eq, ret = daily["equity"], daily["returns"]
    dd = drawdown_duration(eq)
    out = {
        "Total Return": total_return(eq),
        "Annualised Return": annualised_return(eq),
        "Annualised Vol": annualised_vol(ret),
        "Sharpe": sharpe_ratio(ret, rf),
        "Sortino": sortino_ratio(ret, rf),
        "Calmar": calmar_ratio(eq),
        "Max Drawdown": max_drawdown(eq),
        "Max DD Duration (days)": dd["max_duration_days"],
        "Total Costs": float(daily["costs"].sum()),
        "Avg Open Pairs": float(daily["n_open"].mean()),
    }
    out.update(trade_stats(trades))
    return out


def regime_breakdown(daily: pd.DataFrame, rf: float = 0.0) -> pd.DataFrame:
    """Does the strategy actually behave differently across regimes?

    This is the honest diagnostic for the whole regime module -- if high-vol
    and low-vol Sharpe are indistinguishable, the regime overlay is decoration.
    """
    if "regime" not in daily.columns:
        return pd.DataFrame()

    rows = []
    for regime, grp in daily.groupby("regime"):
        r = grp["returns"]
        rows.append({
            "Regime": regime,
            "Days": len(grp),
            "% of Sample": len(grp) / len(daily),
            "Total P&L": grp["net_pnl"].sum(),
            "Mean Daily P&L": grp["net_pnl"].mean(),
            "Annualised Vol": annualised_vol(r),
            "Sharpe": sharpe_ratio(r, rf),
            "Sortino": sortino_ratio(r, rf),
            "Hit Rate (days)": float((grp["net_pnl"] > 0).mean()),
            "Avg Open Pairs": grp["n_open"].mean(),
        })
    return pd.DataFrame(rows).set_index("Regime")


def monthly_returns_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Year x Month grid of compounded monthly returns."""
    r = daily["returns"].dropna()
    if r.empty:
        return pd.DataFrame()
    monthly = (1 + r).resample("ME").prod() - 1
    tbl = pd.DataFrame({
        "year": monthly.index.year,
        "month": monthly.index.month,
        "ret": monthly.values,
    })
    return tbl.pivot(index="year", columns="month", values="ret")


def rolling_sharpe(returns: pd.Series, window: int = 126, rf: float = 0.0) -> pd.Series:
    """Rolling 6-month (126d) Sharpe."""
    r = _clean(returns) - rf / TRADING_DAYS
    mu = r.rolling(window, min_periods=window).mean()
    sd = r.rolling(window, min_periods=window).std(ddof=1)
    return (mu / sd.replace(0, np.nan)) * np.sqrt(TRADING_DAYS)


def benchmark_comparison(daily: pd.DataFrame, index: pd.Series, rf: float = 0.0) -> pd.DataFrame:
    """Side-by-side vs buy-and-hold NIFTY, plus the strategy's beta to it.

    A market-neutral book should show a beta close to zero. If it doesn't, the
    hedge ratios are stale and you are running directional risk you didn't
    intend to.
    """
    bench = index.reindex(daily.index).ffill()
    bret = bench.pct_change().dropna()
    sret = daily["returns"].reindex(bret.index).dropna()
    common = bret.index.intersection(sret.index)
    bret, sret = bret.loc[common], sret.loc[common]

    beta = float(np.cov(sret, bret)[0, 1] / np.var(bret)) if len(bret) > 2 else np.nan
    corr = float(np.corrcoef(sret, bret)[0, 1]) if len(bret) > 2 else np.nan

    return pd.DataFrame({
        "Strategy": {
            "Annualised Return": annualised_return(daily["equity"]),
            "Annualised Vol": annualised_vol(sret),
            "Sharpe": sharpe_ratio(sret, rf),
            "Max Drawdown": max_drawdown(daily["equity"]),
            "Beta to NIFTY": beta,
            "Correlation to NIFTY": corr,
        },
        "NIFTY 50 (B&H)": {
            "Annualised Return": annualised_return(bench),
            "Annualised Vol": annualised_vol(bret),
            "Sharpe": sharpe_ratio(bret, rf),
            "Max Drawdown": max_drawdown(bench),
            "Beta to NIFTY": 1.0,
            "Correlation to NIFTY": 1.0,
        },
    })
