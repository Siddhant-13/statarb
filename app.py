"""
app.py
------
Statistical Arbitrage Pairs Trading System -- Streamlit research interface.

Run:  streamlit run app.py
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtester import BacktestConfig, run_backtest
from data_loader import (UNIVERSE, bucket_report, load_index, load_universe,
                         load_universe_from_csv, synthetic_universe)
from metrics import (benchmark_comparison, drawdown_series, monthly_returns_table,
                     regime_breakdown, rolling_sharpe, summary)
from pair_selection import build_spread, dedupe_pairs, screen_pairs
from position_sizing import RiskBudget, spread_volatility
from regime import (HIGH, fit_regimes, realized_vol, regime_bands,
                    regime_diagnostics)
from signals import SignalParams, extract_trades, generate_signals

# ---------------------------------------------------------------------------
# Page config and theme
# ---------------------------------------------------------------------------
st.set_page_config(page_title="StatArb | Pairs Research", layout="wide",
                   initial_sidebar_state="expanded")

GREEN, RED, BLUE, GREY = "#1a9c5b", "#d1414a", "#3b6ea5", "#9aa0a6"
SHADE = "rgba(150,150,150,0.18)"

PLOT_LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=40, r=20, t=45, b=35),
    font=dict(family="Inter, Helvetica, sans-serif", size=12),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
)

st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1500px;}
  h1 {font-size: 1.7rem !important; letter-spacing: -0.02em;}
  h2 {font-size: 1.15rem !important;}
  [data-testid="stMetricValue"] {font-size: 1.35rem;}
  [data-testid="stMetricLabel"] {font-size: .78rem; color:#5f6368;}
  .stTabs [data-baseweb="tab"] {font-size: .9rem; padding: 0 14px;}
  .caption {color:#5f6368; font-size:.82rem;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Downloading NSE prices...", ttl=60 * 60 * 12)
def get_live_data(years: int, tickers: tuple):
    prices, sectors = load_universe(list(tickers), years=years)
    index = load_index(years=years)
    common = prices.index.intersection(index.index)
    return prices.loc[common], sectors, index.loc[common]


@st.cache_data(show_spinner="Downloading custom universe (first run is slow)...",
               ttl=60 * 60 * 12)
def get_csv_data(years: int, tickers_csv: str, sectors_csv: str,
                 max_tickers, min_bucket: int):
    prices, sectors = load_universe_from_csv(
        tickers_csv, sectors_csv, years=years,
        min_bucket_size=min_bucket, max_tickers=max_tickers,
    )
    index = load_index(years=years)
    common = prices.index.intersection(index.index)
    return prices.loc[common], sectors, index.loc[common]


@st.cache_data(show_spinner=False)
def get_demo_data(n_days: int = 900):
    return synthetic_universe(n_days=n_days, seed=7)


@st.cache_data(show_spinner="Screening pairs for cointegration...")
def cached_screen(prices: pd.DataFrame, sectors: dict, max_p: float,
                  max_hl: float, within: bool, fdr):
    return screen_pairs(prices, sectors, max_pvalue=max_p, max_half_life=max_hl,
                        within_sector=within, fdr=fdr)


@st.cache_data(show_spinner="Fitting regime model...")
def cached_regimes(index: pd.Series, window: int):
    model, regimes = fit_regimes(index, window=window)
    return model, regimes, regime_diagnostics(regimes, model)


@st.cache_data(show_spinner="Running walk-forward backtest...")
def cached_backtest(prices, index, sectors, cfg_dict):
    cfg = BacktestConfig(
        lookback_days=cfg_dict["lookback"],
        reselect_every=cfg_dict["reselect"],
        cost_per_leg=cfg_dict["cost"],
        slippage_per_leg=cfg_dict["slip"],
        signal=SignalParams(entry_z=cfg_dict["entry_z"], exit_z=cfg_dict["exit_z"],
                            stop_z=cfg_dict["stop_z"], window=cfg_dict["window"]),
        budget=RiskBudget(total_capital=cfg_dict["capital"],
                          max_open_pairs=cfg_dict["max_pairs"],
                          max_alloc_per_pair=cfg_dict["max_alloc"],
                          high_vol_multiplier=cfg_dict["hv_mult"],
                          pause_in_high_vol=cfg_dict["pause"]),
        max_pvalue=cfg_dict["max_p"],
        max_half_life=cfg_dict["max_hl"],
        within_sector=cfg_dict["within"],
        fdr=cfg_dict["fdr"],
        use_regime=cfg_dict["use_regime"],
    )
    return run_backtest(prices, index, sectors, cfg)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Parameters")

source = st.sidebar.radio(
    "Data source",
    ["Live (yfinance)", "Custom CSV universe", "Offline demo"],
    help="Custom CSV lets you screen a wider universe (e.g. NIFTY 500). "
         "Offline demo uses synthetic series with planted cointegration.",
)

tickers_csv = sectors_csv = None
max_custom = None

with st.sidebar.expander("Universe", expanded=source == "Custom CSV universe"):
    years = st.slider("Years of history", 2, 6, 3)

    if source == "Custom CSV universe":
        tickers_csv = st.text_input("Tickers CSV path", "nifty500.csv")
        sectors_csv = st.text_input("Sectors CSV path", "sectors.csv",
                                    help="Generate with: python fetch_sectors.py "
                                         "--input nifty500.csv --output sectors.csv")
        max_custom = st.slider("Cap universe size", 50, 500, 250, 25,
                               help="Downloading 500 tickers takes a few minutes "
                                    "on first run. Cached afterwards.")
        min_bucket = st.slider("Min names per sector bucket", 2, 12, 5,
                               help="Buckets smaller than this are dropped -- too "
                                    "few pairs to distinguish signal from luck.")
    else:
        n_tickers = st.slider("Universe size", 10, len(UNIVERSE),
                              min(50, len(UNIVERSE)))
        min_bucket = 4

    within_sector = st.checkbox("Screen within sector only", True,
                                help="Cross-sector cointegration is usually spurious "
                                     "and it multiplies the number of tests.")

st.sidebar.subheader("Pair screen")
max_p = st.sidebar.slider("Max cointegration p-value", 0.01, 0.10, 0.05, 0.01)
max_hl = st.sidebar.slider("Max half-life (days)", 5, 120, 60, 5)
use_fdr = st.sidebar.checkbox("Benjamini-Hochberg FDR control", True,
                              help="Screening ~1,200 pairs at 5% yields ~60 false "
                                   "positives by chance. This controls for that.")
fdr_level = st.sidebar.slider("FDR level", 0.05, 0.25, 0.10, 0.05,
                              disabled=not use_fdr)

st.sidebar.subheader("Signal")
window = st.sidebar.slider("Rolling z-score window", 10, 120, 20, 5)
entry_z = st.sidebar.slider("Entry |z|", 1.0, 3.5, 2.0, 0.1)
exit_z = st.sidebar.slider("Exit |z|", 0.0, 1.5, 0.5, 0.1)
stop_z = st.sidebar.slider("Stop-loss |z|", 2.5, 6.0, 4.0, 0.5)

st.sidebar.subheader("Regime overlay")
use_regime = st.sidebar.checkbox("Enable HMM regime overlay", True)
hv_mult = st.sidebar.slider("High-vol size multiplier", 0.0, 1.0, 0.50, 0.05,
                            disabled=not use_regime)
pause = st.sidebar.checkbox("Pause new entries in high vol", False,
                            disabled=not use_regime)
vol_window = st.sidebar.slider("Realized vol window", 10, 60, 20, 5)

st.sidebar.subheader("Risk budget")
capital = st.sidebar.number_input("Total capital (INR)", 1_000_000, 1_000_000_000,
                                  10_000_000, step=1_000_000)
max_pairs = st.sidebar.slider("Max simultaneous pairs", 1, 20, 8)
max_alloc = st.sidebar.slider("Max allocation per pair", 0.05, 1.0, 0.20, 0.05)

st.sidebar.subheader("Backtest")
lookback = st.sidebar.slider("Training window (days)", 250, 756, 504, 21)
reselect = st.sidebar.slider("Re-select every (days)", 21, 126, 63, 21)
cost_bps = st.sidebar.slider("Cost per leg (bps)", 0.0, 20.0, 5.0, 0.5)
slip_bps = st.sidebar.slider("Slippage per leg (bps)", 0.0, 20.0, 3.0, 0.5)

run_bt = st.sidebar.button("Run backtest", type="primary", width='stretch')


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
st.title("Statistical Arbitrage — Cointegration Pairs with Regime-Aware Sizing")
st.markdown('<p class="caption">Engle-Granger pair discovery · OU half-life filtering · '
            '2-state HMM volatility regimes · inverse-volatility risk parity · '
            'walk-forward out-of-sample backtest</p>', unsafe_allow_html=True)

prices, sectors, index = pd.DataFrame(), {}, pd.Series(dtype=float)
using_demo = source == "Offline demo"

if source == "Live (yfinance)":
    try:
        tickers = tuple(list(UNIVERSE.keys())[:n_tickers])
        prices, sectors, index = get_live_data(years, tickers)
        if prices.empty or len(prices) < 120 or index.empty:
            raise RuntimeError("yfinance returned insufficient data")
    except Exception as e:
        st.warning(f"Live data unavailable ({e}). Using the offline demo universe — "
                   "synthetic series with planted cointegration.")
        using_demo = True

elif source == "Custom CSV universe":
    if not os.path.exists(tickers_csv or ""):
        st.error(f"Tickers CSV not found: `{tickers_csv}`. Put it in the project "
                 f"folder or give a full path.")
        st.stop()
    if not os.path.exists(sectors_csv or ""):
        st.error(
            f"Sectors CSV not found: `{sectors_csv}`.\n\n"
            f"Generate it first:\n\n"
            f"`python fetch_sectors.py --input {tickers_csv} --output {sectors_csv}`\n\n"
            f"Without sector buckets the screen tests every possible pair — for 500 "
            f"names that is ~125,000 hypothesis tests."
        )
        st.stop()
    try:
        prices, sectors, index = get_csv_data(years, tickers_csv, sectors_csv,
                                              max_custom, min_bucket)
        if prices.empty or len(prices) < 120:
            raise RuntimeError("insufficient data after cleaning")
    except Exception as e:
        st.error(f"Custom universe load failed: {e}")
        st.stop()

if using_demo:
    prices, sectors, index = get_demo_data(900)

if prices.empty:
    st.error("No price data available.")
    st.stop()

if using_demo and source.startswith("Live"):
    st.info("Showing synthetic demo data. Results are illustrative, not real NSE history.")

fdr_arg = fdr_level if use_fdr else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tickers", f"{prices.shape[1]}")
c2.metric("Observations", f"{len(prices):,}")
c3.metric("From", prices.index[0].strftime("%d %b %Y"))
c4.metric("To", prices.index[-1].strftime("%d %b %Y"))

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Universe & Pair Discovery", "Spread Analysis", "Regime Detection",
    "Backtest Results", "Live Signals",
])

# ---------------------------------------------------------------------------
# TAB 1 -- Pair discovery
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Cointegration screen")
    st.markdown(
        '<p class="caption">Every within-sector pair is tested with the Engle-Granger '
        'two-step procedure in both directions; the stronger direction is kept. '
        'Survivors are filtered on OU half-life and ranked on a blend of '
        'cointegration strength and reversion speed. <b>Note:</b> this tab screens on '
        'the full sample and is for exploration only — the backtest re-screens on '
        'trailing data at each re-selection date.</p>',
        unsafe_allow_html=True)

    with st.expander("Universe composition — how many tests is this screen running?"):
        rep = bucket_report(sectors, min_bucket_size=min_bucket)
        n_all = len(sectors)
        n_bucketed = int(rep[rep["usable"]]["n_pairs"].sum()) if len(rep) else 0
        n_unbucketed = n_all * (n_all - 1) // 2
        b1, b2, b3 = st.columns(3)
        b1.metric("Sector buckets", int(rep["usable"].sum()) if len(rep) else 0)
        b2.metric("Tests run (bucketed)", f"{n_bucketed:,}")
        b3.metric("Tests if unbucketed", f"{n_unbucketed:,}")
        st.dataframe(rep, width='stretch', hide_index=True)
        st.markdown(
            '<p class="caption">Bucketing is not just a compute saving. Every test '
            'you run costs statistical power under FDR correction, and a pair with '
            'no shared economic driver has no reason to re-converge once it '
            'diverges — a low p-value across unrelated sectors is a coincidence '
            'with a number attached.</p>', unsafe_allow_html=True)

    screened = cached_screen(prices, sectors, max_p, float(max_hl),
                             within_sector, fdr_arg)

    if screened.empty:
        st.warning("No pairs survived the screen. Loosen the p-value or half-life "
                   "filters, or disable FDR control.")
    else:
        deduped = dedupe_pairs(screened, max_uses_per_stock=2)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Pairs passing screen", len(screened))
        k2.metric("After de-duplication", len(deduped))
        k3.metric("Median p-value", f"{screened['pvalue'].median():.4f}")
        k4.metric("Median half-life", f"{screened['half_life'].median():.1f}d")

        show = screened.copy()
        show["pvalue"] = show["pvalue"].map(lambda v: f"{v:.5f}")
        show["beta"] = show["beta"].round(4)
        show["alpha"] = show["alpha"].round(2)
        show["half_life"] = show["half_life"].round(1)
        show["score"] = show["score"].round(3)
        st.dataframe(
            show[["pair", "sector", "pvalue", "half_life", "beta", "alpha", "score"]],
            width='stretch', height=340, hide_index=True,
        )

        colA, colB = st.columns([1, 1])
        with colA:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=screened["half_life"], y=screened["pvalue"],
                mode="markers", marker=dict(size=9, color=BLUE, opacity=0.75),
                text=screened["pair"], name="pairs",
                hovertemplate="%{text}<br>half-life %{x:.1f}d<br>p=%{y:.5f}<extra></extra>",
            ))
            fig.update_layout(title="Screen landscape: reversion speed vs cointegration strength",
                              xaxis_title="Half-life (days)", yaxis_title="EG p-value",
                              height=380, **PLOT_LAYOUT)
            st.plotly_chart(fig, width='stretch')

        with colB:
            sel = st.selectbox("Inspect price series", screened["pair"].tolist(),
                               key="t1_pair")
            row = screened[screened["pair"] == sel].iloc[0]
            fig2 = make_subplots(specs=[[{"secondary_y": True}]])
            fig2.add_trace(go.Scatter(x=prices.index, y=prices[row.stock_a],
                                      name=row.stock_a, line=dict(color=BLUE, width=1.4)),
                           secondary_y=False)
            fig2.add_trace(go.Scatter(x=prices.index, y=prices[row.stock_b],
                                      name=row.stock_b, line=dict(color=GREY, width=1.4)),
                           secondary_y=True)
            fig2.update_layout(title=f"{sel} — β={row.beta:.3f}, half-life={row.half_life:.1f}d",
                               height=380, **PLOT_LAYOUT)
            st.plotly_chart(fig2, width='stretch')

# ---------------------------------------------------------------------------
# TAB 2 -- Spread analysis
# ---------------------------------------------------------------------------
with tab2:
    screened = cached_screen(prices, sectors, max_p, float(max_hl),
                             within_sector, fdr_arg)
    if screened.empty:
        st.warning("No pairs available. Adjust the screen parameters.")
    else:
        sel = st.selectbox("Pair", screened["pair"].tolist(), key="t2_pair")
        row = screened[screened["pair"] == sel].iloc[0]

        params = SignalParams(entry_z=entry_z, exit_z=exit_z,
                              stop_z=stop_z, window=window)
        sig = generate_signals(prices[row.stock_a], prices[row.stock_b],
                               row.beta, row.alpha, params)
        trades = extract_trades(sig)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("p-value", f"{row.pvalue:.5f}")
        m2.metric("Half-life", f"{row.half_life:.1f}d")
        m3.metric("Hedge ratio β", f"{row.beta:.3f}")
        m4.metric("Round trips", len(trades))
        if len(trades):
            m5.metric("Hit rate (gross)",
                      f"{(trades['pnl_spread_points'] > 0).mean():.0%}")

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.45, 0.55], vertical_spacing=0.07,
                            subplot_titles=("Spread (A − βB − α)", "Rolling z-score & signals"))

        fig.add_trace(go.Scatter(x=sig.index, y=sig["spread"], name="spread",
                                 line=dict(color=BLUE, width=1.3)), row=1, col=1)
        fig.add_hline(y=sig["spread"].mean(), line=dict(color=GREY, dash="dot"),
                      row=1, col=1)

        fig.add_trace(go.Scatter(x=sig.index, y=sig["zscore"], name="z-score",
                                 line=dict(color=BLUE, width=1.2)), row=2, col=1)
        for lvl, dash, col in [(entry_z, "dash", RED), (-entry_z, "dash", GREEN),
                               (exit_z, "dot", GREY), (-exit_z, "dot", GREY),
                               (stop_z, "longdash", RED), (-stop_z, "longdash", RED)]:
            fig.add_hline(y=lvl, line=dict(color=col, dash=dash, width=1), row=2, col=1)

        longs = sig[sig["event"] == "ENTRY_LONG"]
        shorts = sig[sig["event"] == "ENTRY_SHORT"]
        exits = sig[sig["event"].isin(["EXIT", "TIME_EXIT"])]
        stops = sig[sig["event"] == "STOP"]

        fig.add_trace(go.Scatter(x=longs.index, y=longs["zscore"], mode="markers",
                                 name="enter long spread",
                                 marker=dict(color=GREEN, size=10, symbol="triangle-up")),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=shorts.index, y=shorts["zscore"], mode="markers",
                                 name="enter short spread",
                                 marker=dict(color=RED, size=10, symbol="triangle-down")),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=exits.index, y=exits["zscore"], mode="markers",
                                 name="exit", marker=dict(color=GREY, size=7, symbol="circle")),
                      row=2, col=1)
        fig.add_trace(go.Scatter(x=stops.index, y=stops["zscore"], mode="markers",
                                 name="stop", marker=dict(color=RED, size=9, symbol="x")),
                      row=2, col=1)

        fig.update_layout(height=620, **PLOT_LAYOUT)
        st.plotly_chart(fig, width='stretch')

        if len(trades):
            st.markdown("**Round-trip log** (P&L in spread points, gross of costs)")
            t = trades.copy()
            for c in ["entry_z", "exit_z", "pnl_spread_points"]:
                t[c] = t[c].round(2)
            st.dataframe(t, width='stretch', height=260, hide_index=True)

# ---------------------------------------------------------------------------
# TAB 3 -- Regime detection
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Volatility regimes — 2-state Gaussian HMM on NIFTY 50")
    st.markdown('<p class="caption">Fitted on log of 20-day realized volatility. '
                'Log-space because volatility is right-skewed and a Gaussian emission '
                'on raw vol fits badly. In the backtest this model is refit on trailing '
                'data at every re-selection date and classified with an expanding window.</p>',
                unsafe_allow_html=True)
    try:
        model, regimes, diag = cached_regimes(index, vol_window)

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Mean vol — low regime", f"{diag['mean_vol_low']:.1%}")
        d2.metric("Mean vol — high regime", f"{diag['mean_vol_high']:.1%}")
        d3.metric("Time in high vol", f"{diag['pct_high_vol']:.1%}")
        d4.metric("Regime switches", diag["n_switches"])

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Avg high-vol episode", f"{diag['avg_duration_high']:.0f}d")
        e2.metric("Avg low-vol episode", f"{diag['avg_duration_low']:.0f}d")
        e3.metric("P(stay | high)", f"{diag.get('p_stay_high', 0):.3f}")
        e4.metric("P(stay | low)", f"{diag.get('p_stay_low', 0):.3f}")

        vol = realized_vol(index, window=vol_window)
        bands = regime_bands(regimes)

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.55, 0.45], vertical_spacing=0.07,
                            subplot_titles=("NIFTY 50 with high-volatility shading",
                                            "20-day realized volatility (annualised)"))
        fig.add_trace(go.Scatter(x=index.index, y=index.values, name="NIFTY 50",
                                 line=dict(color=BLUE, width=1.3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=vol.index, y=vol.values, name="realized vol",
                                 line=dict(color=GREY, width=1.2)), row=2, col=1)
        for s, e in bands:
            for r in (1, 2):
                fig.add_vrect(x0=s, x1=e, fillcolor=SHADE, line_width=0,
                              layer="below", row=r, col=1)
        fig.update_yaxes(tickformat=".0%", row=2, col=1)
        fig.update_layout(height=620, **PLOT_LAYOUT)
        st.plotly_chart(fig, width='stretch')

        st.markdown('<p class="caption">Shaded bands are the high-volatility state. '
                    'Persistence matters more than accuracy here: a model that flips '
                    'state every few days is useless for position sizing regardless of '
                    'how well it fits.</p>', unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Regime fitting failed: {e}")

# ---------------------------------------------------------------------------
# TAB 4 -- Backtest
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Walk-forward backtest")
    st.markdown('<p class="caption">Pairs are re-selected on trailing data only and '
                'traded forward out-of-sample until the next re-selection. Signals '
                'observed at day t are filled at day t close and earn day t+1 P&L. '
                'Costs are charged on both legs at entry and exit.</p>',
                unsafe_allow_html=True)

    cfg_dict = dict(lookback=lookback, reselect=reselect, cost=cost_bps / 10000,
                    slip=slip_bps / 10000, entry_z=entry_z, exit_z=exit_z,
                    stop_z=stop_z, window=window, capital=float(capital),
                    max_pairs=max_pairs, max_alloc=max_alloc, hv_mult=hv_mult,
                    pause=pause, max_p=max_p, max_hl=float(max_hl),
                    within=within_sector, fdr=fdr_arg, use_regime=use_regime)

    if run_bt or st.session_state.get("bt_done"):
        st.session_state["bt_done"] = True
        try:
            res = cached_backtest(prices, index, sectors, cfg_dict)
            s = summary(res.daily, res.trades)

            r1 = st.columns(5)
            r1[0].metric("Total return", f"{s['Total Return']:.2%}")
            r1[1].metric("Annualised", f"{s['Annualised Return']:.2%}")
            r1[2].metric("Sharpe", f"{s['Sharpe']:.2f}")
            r1[3].metric("Sortino", f"{s['Sortino']:.2f}")
            r1[4].metric("Calmar", f"{s['Calmar']:.2f}")

            r2 = st.columns(5)
            r2[0].metric("Max drawdown", f"{s['Max Drawdown']:.2%}")
            r2[1].metric("DD duration", f"{s['Max DD Duration (days)']}d")
            r2[2].metric("Ann. vol", f"{s['Annualised Vol']:.2%}")
            r2[3].metric("Trades", s["n_trades"])
            r2[4].metric("Win rate", f"{s['win_rate']:.1%}")

            r3 = st.columns(5)
            r3[0].metric("Avg win", f"₹{s['avg_win']:,.0f}")
            r3[1].metric("Avg loss", f"₹{s['avg_loss']:,.0f}")
            r3[2].metric("Profit factor", f"{s['profit_factor']:.2f}")
            r3[3].metric("Avg holding", f"{s['avg_holding_days']:.0f}d")
            r3[4].metric("Total costs", f"₹{s['Total Costs']:,.0f}")

            # Equity + drawdown
            dd = drawdown_series(res.daily["equity"])
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                row_heights=[0.62, 0.38], vertical_spacing=0.07,
                                subplot_titles=("Equity curve (net of costs)", "Drawdown"))
            fig.add_trace(go.Scatter(x=res.daily.index, y=res.daily["equity"],
                                     name="equity", line=dict(color=BLUE, width=1.6)),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="drawdown",
                                     fill="tozeroy", line=dict(color=RED, width=1)),
                          row=2, col=1)
            hv = res.regimes[res.regimes == HIGH]
            if len(hv):
                for s_, e_ in regime_bands(res.regimes):
                    for r in (1, 2):
                        fig.add_vrect(x0=s_, x1=e_, fillcolor=SHADE, line_width=0,
                                      layer="below", row=r, col=1)
            fig.update_yaxes(tickformat=".1%", row=2, col=1)
            fig.update_layout(height=560, **PLOT_LAYOUT)
            st.plotly_chart(fig, width='stretch')

            cA, cB = st.columns(2)
            with cA:
                st.markdown("**Performance by volatility regime**")
                rb = regime_breakdown(res.daily)
                st.dataframe(rb.style.format({
                    "% of Sample": "{:.1%}", "Total P&L": "₹{:,.0f}",
                    "Mean Daily P&L": "₹{:,.0f}", "Annualised Vol": "{:.2%}",
                    "Sharpe": "{:.2f}", "Sortino": "{:.2f}",
                    "Hit Rate (days)": "{:.1%}", "Avg Open Pairs": "{:.2f}",
                }), width='stretch')
                st.markdown('<p class="caption">If high-vol and low-vol Sharpe are '
                            'statistically indistinguishable, the regime overlay is '
                            'decoration — say so rather than dressing it up.</p>',
                            unsafe_allow_html=True)

            with cB:
                st.markdown("**Strategy vs NIFTY 50 buy-and-hold**")
                try:
                    bc = benchmark_comparison(res.daily, index)
                    st.dataframe(bc.style.format("{:.3f}"), width='stretch')
                    st.markdown('<p class="caption">Beta to NIFTY should sit near zero. '
                                'If it does not, the hedge ratios are stale and you are '
                                'running unintended directional risk.</p>',
                                unsafe_allow_html=True)
                except Exception as e:
                    st.info(f"Benchmark comparison unavailable: {e}")

            # Monthly heatmap + rolling Sharpe
            cC, cD = st.columns(2)
            with cC:
                mt = monthly_returns_table(res.daily)
                if not mt.empty:
                    hm = go.Figure(go.Heatmap(
                        z=mt.values * 100, x=[f"M{c}" for c in mt.columns],
                        y=mt.index.astype(str),
                        colorscale=[[0, RED], [0.5, "#ffffff"], [1, GREEN]],
                        zmid=0, colorbar=dict(title="%"),
                        hovertemplate="%{y} %{x}: %{z:.2f}%<extra></extra>"))
                    hm.update_layout(title="Monthly returns (%)", height=320, **PLOT_LAYOUT)
                    st.plotly_chart(hm, width='stretch')
            with cD:
                rs = rolling_sharpe(res.daily["returns"], 126).dropna()
                rfig = go.Figure()
                if len(rs):
                    rfig.add_trace(go.Scatter(x=rs.index, y=rs.values, name="6m Sharpe",
                                              line=dict(color=BLUE, width=1.4)))
                    rfig.add_hline(y=0, line=dict(color=GREY, dash="dot"))
                    rfig.add_hline(y=1, line=dict(color=GREEN, dash="dot"))
                rfig.update_layout(title="Rolling 6-month Sharpe", height=320, **PLOT_LAYOUT)
                st.plotly_chart(rfig, width='stretch')

            with st.expander("Trade log"):
                if not res.trades.empty:
                    t = res.trades.copy()
                    for c in ["entry_z", "exit_z", "gross_pnl", "costs", "net_pnl", "units"]:
                        if c in t:
                            t[c] = t[c].round(2)
                    st.dataframe(t, width='stretch', height=380, hide_index=True)

            with st.expander("Pair selection history (per re-selection date)"):
                if not res.selections.empty:
                    st.dataframe(res.selections.round(4), width='stretch',
                                 height=340, hide_index=True)

            st.session_state["last_result"] = res
        except Exception as e:
            st.error(f"Backtest failed: {e}")
    else:
        st.info("Set parameters in the sidebar, then press **Run backtest**.")

# ---------------------------------------------------------------------------
# TAB 5 -- Live signals
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("Current signal dashboard")
    st.markdown('<p class="caption">Where every screened pair sits relative to its '
                'entry threshold as of the latest close.</p>', unsafe_allow_html=True)

    screened = cached_screen(prices, sectors, max_p, float(max_hl),
                             within_sector, fdr_arg)
    if screened.empty:
        st.warning("No pairs to monitor.")
    else:
        params = SignalParams(entry_z=entry_z, exit_z=exit_z,
                              stop_z=stop_z, window=window)
        rows = []
        for r in screened.itertuples():
            sig = generate_signals(prices[r.stock_a], prices[r.stock_b],
                                   r.beta, r.alpha, params)
            sig = sig.dropna(subset=["zscore"])
            if sig.empty:
                continue
            last = sig.iloc[-1]
            z = float(last["zscore"])
            pos = int(last["position"])
            if pos == 1:
                state = "OPEN — long spread"
            elif pos == -1:
                state = "OPEN — short spread"
            elif abs(z) >= entry_z * 0.8:
                state = "APPROACHING entry"
            else:
                state = "flat"
            rows.append({
                "pair": r.pair, "sector": r.sector, "z-score": round(z, 2),
                "distance to entry": round(entry_z - abs(z), 2),
                "state": state, "half-life": round(r.half_life, 1),
                "p-value": round(r.pvalue, 5), "beta": round(r.beta, 3),
                "spread": round(float(last["spread"]), 2),
            })

        live = pd.DataFrame(rows).sort_values("distance to entry")
        open_now = live[live["state"].str.startswith("OPEN")]
        near = live[live["state"] == "APPROACHING entry"]

        k1, k2, k3 = st.columns(3)
        k1.metric("Open positions", len(open_now))
        k2.metric("Near threshold", len(near))
        k3.metric("Monitored pairs", len(live))

        if len(open_now):
            st.markdown("**Open positions**")
            st.dataframe(open_now, width='stretch', hide_index=True)
        if len(near):
            st.markdown("**Approaching entry**")
            st.dataframe(near, width='stretch', hide_index=True)

        st.markdown("**All monitored pairs**")
        fig = go.Figure()
        colors = [GREEN if z < -entry_z else RED if z > entry_z else BLUE
                  for z in live["z-score"]]
        fig.add_trace(go.Bar(x=live["pair"], y=live["z-score"],
                             marker_color=colors, name="z-score"))
        for lvl, col in [(entry_z, RED), (-entry_z, GREEN)]:
            fig.add_hline(y=lvl, line=dict(color=col, dash="dash"))
        fig.update_layout(title="Current z-score by pair", height=420,
                          xaxis_tickangle=-45, **PLOT_LAYOUT)
        st.plotly_chart(fig, width='stretch')
        st.dataframe(live, width='stretch', height=320, hide_index=True)

st.markdown("---")
st.markdown('<p class="caption">Research tool. Backtested results are net of modelled '
            'costs but exclude borrow costs on the short leg, NSE securities '
            'transaction tax, impact beyond the modelled slippage, and any '
            'stock-level short-sale constraints — all of which matter materially for '
            'a real Indian equity market-neutral book.</p>', unsafe_allow_html=True)