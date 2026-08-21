"""Integration test: full walk-forward backtest on synthetic data, offline."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from backtester import BacktestConfig, run_backtest
from data_loader import synthetic_universe
from metrics import regime_breakdown, summary
from position_sizing import RiskBudget, inverse_vol_weights
from regime import fit_regimes, regime_diagnostics
from signals import SignalParams

results = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    results.append(tag)
    print(f"[{tag}] {name}  {detail}")


def test_inverse_vol_weights():
    w = inverse_vol_weights({"a": 1.0, "b": 2.0, "c": 4.0}, max_alloc_per_pair=1.0)
    check("weights sum to 1", abs(sum(w.values()) - 1) < 1e-9)
    check("lower vol gets larger weight", w["a"] > w["b"] > w["c"],
          f"{ {k: round(v,3) for k,v in w.items()} }")
    # Risk parity property: weight * vol should be equal across pairs
    prod = [w["a"] * 1.0, w["b"] * 2.0, w["c"] * 4.0]
    check("equal risk contribution (w*sigma equal)",
          max(prod) - min(prod) < 1e-9, f"w*sigma={[round(p,4) for p in prod]}")

    wc = inverse_vol_weights({"a": 1.0, "b": 8.0}, max_alloc_per_pair=0.6)
    check("cap is respected", max(wc.values()) <= 0.6 + 1e-9,
          f"{ {k: round(v,3) for k,v in wc.items()} }")


def test_regime_fit():
    _, _, index = synthetic_universe(n_days=900, seed=3)
    model, regimes = fit_regimes(index, window=20)
    diag = regime_diagnostics(regimes, model)
    check("HMM separates the two vol levels",
          diag["mean_vol_high"] > diag["mean_vol_low"] * 1.5,
          f"low={diag['mean_vol_low']:.1%} high={diag['mean_vol_high']:.1%}")
    check("regimes are persistent (not day-to-day flicker)",
          diag["avg_duration_high"] > 5 and diag["avg_duration_low"] > 5,
          f"avg_dur low={diag['avg_duration_low']:.1f}d high={diag['avg_duration_high']:.1f}d")
    check("both regimes present", 0.05 < diag["pct_high_vol"] < 0.95,
          f"pct_high={diag['pct_high_vol']:.1%}")


def test_walkforward():
    prices, sectors, index = synthetic_universe(n_days=900, seed=7)
    cfg = BacktestConfig(
        lookback_days=400,
        reselect_every=63,
        signal=SignalParams(entry_z=2.0, exit_z=0.5, stop_z=4.0, window=20),
        budget=RiskBudget(total_capital=10_000_000, max_open_pairs=4,
                          max_alloc_per_pair=0.35),
        within_sector=True,
        use_regime=True,
    )
    res = run_backtest(prices, index, sectors, cfg)

    check("backtest produced daily records", len(res.daily) > 100,
          f"{len(res.daily)} days")
    check("trades were generated", len(res.trades) > 0, f"{len(res.trades)} trades")

    # No look-ahead: the first traded date must be after the training window
    first_trade_date = res.daily.index[0]
    check("trading starts only after the training window",
          first_trade_date >= prices.index[cfg.lookback_days],
          f"first={first_trade_date.date()} "
          f"cutoff={prices.index[cfg.lookback_days].date()}")

    # Selections must be re-run more than once
    n_reselect = res.selections["reselect_date"].nunique() if len(res.selections) else 0
    check("pairs re-selected multiple times (walk-forward is live)",
          n_reselect >= 2, f"{n_reselect} re-selection dates")

    # Costs must be non-zero and drag on returns
    check("transaction costs are charged", res.daily["costs"].sum() > 0,
          f"total costs={res.daily['costs'].sum():,.0f}")
    check("gross P&L exceeds net P&L (costs bite)",
          res.daily["gross_pnl"].sum() > res.daily["net_pnl"].sum())

    # Risk budget respected
    check("never exceeds max_open_pairs",
          res.daily["n_open"].max() <= cfg.budget.max_open_pairs,
          f"max_open={res.daily['n_open'].max()}")

    s = summary(res.daily, res.trades)
    check("metrics compute without error", np.isfinite(s["Sharpe"]),
          f"Sharpe={s['Sharpe']:.2f} AnnRet={s['Annualised Return']:.1%} "
          f"MaxDD={s['Max Drawdown']:.1%} trades={s['n_trades']} "
          f"win_rate={s['win_rate']:.1%} avg_hold={s['avg_holding_days']:.0f}d")

    rb = regime_breakdown(res.daily)
    check("regime breakdown produced", len(rb) >= 1, f"\n{rb.round(3).to_string()}")

    # Sanity: equity curve is internally consistent
    recon = cfg.budget.total_capital + res.daily["net_pnl"].cumsum()
    check("equity curve reconciles to cumulative net P&L",
          np.allclose(recon.values, res.daily["equity"].values, atol=1e-6))

    return res


def test_no_lookahead_stability():
    """Truncating the sample must not change earlier backtest results."""
    prices, sectors, index = synthetic_universe(n_days=900, seed=7)
    cfg = BacktestConfig(lookback_days=400, reselect_every=63, use_regime=False,
                         budget=RiskBudget(max_open_pairs=4))

    full = run_backtest(prices, index, sectors, cfg)
    trunc = run_backtest(prices.iloc[:700], index.iloc[:700], sectors, cfg)

    common = full.daily.index.intersection(trunc.daily.index)
    common = common[:len(common) - 5]  # ignore the final partial block
    same = np.allclose(full.daily.loc[common, "net_pnl"].values,
                       trunc.daily.loc[common, "net_pnl"].values, atol=1e-6)
    check("results on early dates are unchanged by future data (no look-ahead)",
          same, f"{len(common)} overlapping days compared")


if __name__ == "__main__":
    test_inverse_vol_weights()
    test_regime_fit()
    res = test_walkforward()
    test_no_lookahead_stability()

    n_fail = results.count("FAIL")
    print("\n" + "=" * 60)
    print(f"{len(results) - n_fail}/{len(results)} checks passed")
    sys.exit(1 if n_fail else 0)
