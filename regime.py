"""
regime.py
---------
Two-state Gaussian HMM volatility regime classifier fitted on the NIFTY 50.

Rationale: pairs relationships break down disproportionately during volatility
regime shifts -- correlations go to one, the "cheap" leg keeps getting cheaper,
and a mean-reversion book bleeds. Rather than trading blind, classify the
market into low/high vol states and throttle risk in the high state.

Look-ahead discipline: `fit_regimes` is for *display*. The backtester calls
`fit_regimes` only on trailing data at each re-selection date and then uses
`predict_regimes` forward, so the classification a trade sees was produced by a
model that had not observed that trade's future.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

LOW, HIGH = 0, 1
LABELS = {LOW: "Low Vol", HIGH: "High Vol"}


def realized_vol(index: pd.Series, window: int = 20, annualise: bool = True) -> pd.Series:
    """Rolling realized volatility of log returns."""
    r = np.log(index / index.shift(1))
    v = r.rolling(window, min_periods=window).std(ddof=1)
    if annualise:
        v = v * np.sqrt(252)
    v.name = "realized_vol"
    return v.dropna()


@dataclass
class RegimeModel:
    model: object
    high_state: int
    mean_vol: dict
    window: int

    def predict(self, vol: pd.Series) -> pd.Series:
        feats = np.log(vol.values).reshape(-1, 1)
        states = self.model.predict(feats)
        mapped = np.where(states == self.high_state, HIGH, LOW)
        return pd.Series(mapped, index=vol.index, name="regime")

    def predict_proba_high(self, vol: pd.Series) -> pd.Series:
        feats = np.log(vol.values).reshape(-1, 1)
        proba = self.model.predict_proba(feats)[:, self.high_state]
        return pd.Series(proba, index=vol.index, name="p_high_vol")


def fit_regimes(
    index: pd.Series,
    window: int = 20,
    seed: int = 42,
    n_iter: int = 200,
) -> Tuple[RegimeModel, pd.Series]:
    """Fit a 2-state Gaussian HMM on log realized vol.

    Log-vol is used rather than raw vol because volatility is right-skewed and
    roughly log-normal; a Gaussian emission on raw vol fits badly.

    Returns (model, regime_series).
    """
    from hmmlearn.hmm import GaussianHMM

    vol = realized_vol(index, window=window)
    if len(vol) < 60:
        raise ValueError("Not enough data to fit a regime model.")

    feats = np.log(vol.values).reshape(-1, 1)

    model = GaussianHMM(
        n_components=2,
        covariance_type="full",
        n_iter=n_iter,
        random_state=seed,
        init_params="stmc",
    )
    model.fit(feats)

    # HMM state labels are arbitrary -- identify which state is the high-vol
    # one by comparing fitted emission means.
    means = model.means_.flatten()
    high_state = int(np.argmax(means))
    mean_vol = {
        "low": float(np.exp(means[1 - high_state])),
        "high": float(np.exp(means[high_state])),
    }

    rm = RegimeModel(model=model, high_state=high_state, mean_vol=mean_vol, window=window)
    return rm, rm.predict(vol)


def regime_diagnostics(regimes: pd.Series, model: Optional[RegimeModel] = None) -> dict:
    """Persistence statistics. A regime model that flips every other day is
    useless for sizing -- expected durations should be in weeks, not days."""
    r = regimes.dropna().astype(int)
    if r.empty:
        return {}

    switches = (r != r.shift(1)).sum() - 1
    durations = {LOW: [], HIGH: []}
    cur, run = r.iloc[0], 1
    for v in r.iloc[1:]:
        if v == cur:
            run += 1
        else:
            durations[cur].append(run)
            cur, run = v, 1
    durations[cur].append(run)

    out = {
        "pct_high_vol": float((r == HIGH).mean()),
        "pct_low_vol": float((r == LOW).mean()),
        "n_switches": int(switches),
        "avg_duration_low": float(np.mean(durations[LOW])) if durations[LOW] else 0.0,
        "avg_duration_high": float(np.mean(durations[HIGH])) if durations[HIGH] else 0.0,
        "n_episodes_high": len(durations[HIGH]),
    }

    if model is not None:
        tm = np.array(model.model.transmat_)
        hs = model.high_state
        out["p_stay_high"] = float(tm[hs, hs])
        out["p_stay_low"] = float(tm[1 - hs, 1 - hs])
        out["mean_vol_low"] = model.mean_vol["low"]
        out["mean_vol_high"] = model.mean_vol["high"]
        # Implied expected duration from the transition matrix: 1/(1-p_stay)
        out["implied_duration_high"] = float(1.0 / max(1e-9, 1 - tm[hs, hs]))
        out["implied_duration_low"] = float(1.0 / max(1e-9, 1 - tm[1 - hs, 1 - hs]))

    return out


def regime_bands(regimes: pd.Series) -> list:
    """Contiguous [start, end] spans of the high-vol regime, for chart shading."""
    r = regimes.dropna().astype(int)
    bands, start = [], None
    for dt, v in r.items():
        if v == HIGH and start is None:
            start = dt
        elif v == LOW and start is not None:
            bands.append((start, dt))
            start = None
    if start is not None:
        bands.append((start, r.index[-1]))
    return bands
