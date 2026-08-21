# Statistical Arbitrage — Cointegration Pairs Trading on NSE Equities

A market-neutral statistical arbitrage system for Indian equities. Pairs are selected by
cointegration, filtered by mean-reversion speed, sized by risk rather than capital, and
tested in a walk-forward backtest designed to avoid look-ahead bias.

**Result: the strategy is not profitable out-of-sample.** Details below.

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Results

Backtested on 224 NIFTY 500 constituents, ~3 years of daily data (Sep 2023 – Aug 2026),
₹1 crore notional, 5 bps cost + 3 bps slippage per leg.

| | 47 stocks | 224 stocks |
|---|---|---|
| Annualised return | −8.35% | −5.21% |
| Sharpe | −1.45 | −0.87 |
| Max drawdown | −11.32% | −6.27% |
| Win rate | 65.4% | 58.2% |
| Profit factor | 0.55 | 0.84 |
| Trades | 107 | 110 |
| Avg holding period | 15d | 17d |

A high win rate with a profit factor below 1 is the signature failure mode of naive
mean reversion: many small convergences, offset by fewer, larger losses when a spread
diverges and does not come back. Widening the universe from 47 to 224 names improved
every metric but did not flip the sign.

Costs were ~2% of capital over the period, roughly a third of the total loss — real, but
not the main driver. Short-leg borrow costs are **not** modelled, so live results would
be worse than shown.

### What the negative result actually says

Not "pairs trading doesn't work." More precisely: a textbook z-score reversion rule on
liquid Indian large and mid caps, tested without look-ahead bias and after costs, does
not make money over this period. The same strategy screened and tested in-sample would
have looked profitable — which is why the walk-forward design is the important part of
this project.

---

## How it works

**Pair selection.** Every within-sector pair is tested for cointegration with the
Engle-Granger two-step procedure. Correlation is deliberately not used: two stocks can
be 0.95 correlated in returns while their price spread wanders off permanently. Pairs
trading needs the *spread level* to be stationary, which is what cointegration tests.

Screening thousands of pairs means thousands of hypothesis tests, and at a 5% threshold
a large fraction of "discoveries" are chance. A Benjamini-Hochberg false discovery rate
correction is applied across the full set of tests. Screening is done within sector
buckets, both to keep the test count manageable and because a pair with no shared
economic driver has no reason to re-converge once it diverges.

**Half-life filter.** A stationary spread with a 200-day half-life is untradeable. The
half-life comes from regressing the spread's daily change on its lagged level:

```
Δs_t = a + b·s_{t-1} + ε
half-life = ln(2) / −ln(1 + b)
```

This is the exact discrete AR(1) solution rather than the common `−ln(2)/b` shortcut,
which overstates half-life by ~12% at b = −0.20.

**Signals.** Spread = A − βB − α, with β from OLS. Enter when the rolling 20-day z-score
crosses ±2, exit inside ±0.5, stop at ±4.

**Sizing.** Weights proportional to 1/σ of each spread, so a volatile pair does not
quietly dominate portfolio risk. Capped per pair, with excess redistributed.

**Regime overlay.** A 2-state Gaussian HMM on log realised NIFTY volatility classifies
each day, and position sizes are cut in the high-volatility state.

**Backtest.** Pairs are re-selected every 63 days using only the trailing 504 days, then
traded forward out-of-sample until the next re-selection. Signals observed at day *t*
fill at day *t* close and earn day *t+1* P&L. Costs are charged on both legs at entry
and exit. Positions are sized at entry and held, rather than rebalanced daily.

---

## Files

| File | Does |
|---|---|
| `data_loader.py` | Price fetching, caching, cleaning, CSV universe loading |
| `fetch_sectors.py` | One-time script to build sector labels for a ticker list |
| `pair_selection.py` | Cointegration tests, half-life, hedge ratios, FDR control, ranking |
| `signals.py` | Spread construction, rolling z-score, entry/exit/stop logic |
| `regime.py` | Realised volatility, HMM regime classification |
| `position_sizing.py` | Inverse-volatility weights, risk budget |
| `backtester.py` | Walk-forward engine with costs |
| `metrics.py` | Sharpe, Sortino, drawdown, trade stats, regime split |
| `app.py` | Streamlit interface |

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/statarb-pairs.git
cd statarb-pairs

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

To use the NIFTY 500 universe, build the sector map once (~3 minutes):

```bash
python fetch_sectors.py --input NIFTY500.csv --output sectors.csv
```

Then launch and pick **Custom CSV universe** in the sidebar:

```bash
streamlit run app.py
```

The app also runs on a built-in 47-name universe, or fully offline on synthetic data if
yfinance is unavailable.

---

## Tests

```bash
python tests/test_core.py       # 25 checks
python tests/test_backtest.py   # 18 checks
```

Everything runs offline against simulated data with known parameters. Notable checks:

- Half-life estimator is unbiased against simulated OU processes at four different decay rates
- Engle-Granger separates constructed cointegrated pairs from independent random walks, and the empirical false-positive rate on independent pairs is measured directly
- Rolling z-score uses trailing data only — truncating the series leaves earlier values unchanged
- **No look-ahead:** running the backtest on truncated price history reproduces earlier days exactly
- Equity curve reconciles to cumulative net P&L; risk budget caps are respected

---

## Limitations

- **Short-leg borrow cost is not modelled.** In Indian cash equities, sustained shorting means futures or SLB, both of which carry daily financing cost. Real results would be worse.
- STT, exchange charges and GST are folded into the flat cost assumption rather than modelled separately.
- Market impact beyond flat slippage is not modelled; fills are assumed at close.
- Hedge ratios are static within each re-selection block. A Kalman filter with time-varying β is the obvious next step.
- Corporate actions such as demergers can leave artefacts in the adjusted price series.

## Possible extensions

- Kalman-filtered dynamic hedge ratios
- Johansen test for cointegrated baskets rather than just pairs
- Breaking down losses by exit reason to separate stop-outs from forced closes at re-selection
- Testing on mid and small caps, where mean reversion is less likely to be arbitraged away