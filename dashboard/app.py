"""Streamlit dashboard — HMM Regime Detection."""
from __future__ import annotations

import logging
import sys
import os

# Ensure project root on path when launched from any directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── ARM64 compat: prevent pandas 3.x from switching to ArrowStringArray,
#    which requires a real pyarrow C extension rather than our stub.
import pandas as _pd_boot
_pd_boot.options.future.infer_string = False

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

from config import (
    ASSETS, REGIME_COLORS, REGIME_LABELS, MODELS_DIR,
    ALPACA_API_KEY, ALPACA_API_SECRET, ALPACA_STREAM_URL,
)
from data.loader import MarketDataLoader, DataLoadError, CryptoStreamClient
from features.engineer import FeatureEngineer
from models.hmm_model import RegimeHMM
from strategy.confirmations import ConfirmationEngine
from strategy.regime_strategy import RegimeStrategy
from backtest.backtester import Backtester, BacktestResult

# ── Page setup ────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("hmm_trader.log", encoding="utf-8"),
    ],
)

st.set_page_config(
    page_title="HMM Regime Detection Dashboard",
    page_icon="📈",
    layout="wide",
)

# ── Helpers ──────────────────────────────────────────────────────────

def _html_table(df: pd.DataFrame) -> None:
    """
    Render a DataFrame as a styled HTML table.
    Bypasses Streamlit's Arrow/pyarrow serialisation path entirely,
    which is necessary on Windows ARM64 where pyarrow is a stub.
    """
    html = df.to_html(border=0, classes="hmm-table")
    st.markdown(
        "<style>"
        ".hmm-table{border-collapse:collapse;width:100%}"
        ".hmm-table th{padding:7px 14px;border:1px solid #bbb;"
        "background:#2c3e50;color:#fff;font-size:0.85em;text-align:left}"
        ".hmm-table td{padding:6px 14px;border:1px solid #ddd;"
        "color:#111;background:#fff;font-size:0.85em;text-align:left}"
        ".hmm-table tr:nth-child(even) td{background:#f3f6f9}"
        "</style>" + html,
        unsafe_allow_html=True,
    )


def _regime_badge(regime: str, conf: float | None = None) -> None:
    """Render a regime badge with automatic black/white text contrast."""
    bg = REGIME_COLORS.get(regime, "#4A4A4A")
    # Hex -> RGB luminance; use white text on dark backgrounds, black on light.
    r, g, b = int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16)
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    text_color = "#fff" if luminance < 0.55 else "#111"
    extra = f" &mdash; {conf:.1%} confidence" if conf is not None else ""
    st.markdown(
        f"<div style='background:{bg};padding:12px;border-radius:8px;"
        f"text-align:center;color:{text_color};font-weight:bold;font-size:1.3em'>"
        f"{regime.upper()}{extra}</div>",
        unsafe_allow_html=True,
    )


# ── Cached data & model loading ───────────────────────────────────────


def _make_loader() -> MarketDataLoader:
    """Create a loader with credentials from config (env vars)."""
    return MarketDataLoader(
        api_key=ALPACA_API_KEY,
        api_secret=ALPACA_API_SECRET,
    )


@st.cache_data(show_spinner="Fetching market data…")
def cached_fetch(symbol: str, period_days: int) -> pd.DataFrame | None:
    try:
        return _make_loader().fetch(symbol, period_days=period_days)
    except DataLoadError as exc:
        st.error(f"Data fetch failed: {exc}")
        return None


@st.cache_data(show_spinner="Engineering features…")
def cached_features(symbol: str, period_days: int) -> pd.DataFrame | None:
    raw = cached_fetch(symbol, period_days)
    if raw is None:
        return None
    engineer = FeatureEngineer()
    return engineer.compute(raw)


@st.cache_data(show_spinner="Training HMM model…")
def cached_train(symbol: str, period_days: int) -> tuple | None:
    """Returns (RegimeHMM, FeatureEngineer, labeled_df) or None.

    Loads a saved model from MODELS_DIR when one exists for today's date,
    avoiding a full retrain on every Streamlit restart.
    """
    import os
    from datetime import date as _date

    engineer = FeatureEngineer()
    try:
        raw = _make_loader().fetch(symbol, period_days=period_days)
    except DataLoadError as exc:
        st.error(f"Data fetch failed: {exc}")
        return None
    featured = engineer.compute(raw)

    train_df, _ = engineer.train_test_split(featured)
    engineer.fit_scaler(train_df)

    X_full = engineer.transform(featured)

    # Build a date-stamped model path so we retrain at most once per day.
    today = _date.today().strftime("%Y%m%d")
    model_path = os.path.join(MODELS_DIR, f"{symbol.replace('/', '_')}_{today}.pkl")

    model = RegimeHMM()
    if os.path.exists(model_path):
        try:
            model.load(model_path)
        except Exception:
            # Corrupt file — fall back to fresh training
            model = RegimeHMM()

    if not model.is_fitted:
        train_end = train_df.index[-1].date()
        X_train = engineer.transform(train_df)
        model.fit(X_train, symbol=symbol, train_end_date=train_end)
        os.makedirs(MODELS_DIR, exist_ok=True)
        model.save(model_path)

    regimes    = model.predict(X_full)
    labeled_df = featured.copy()
    labeled_df["regime"] = regimes

    return model, engineer, labeled_df


@st.cache_data(show_spinner="Running backtest…")
def cached_backtest(symbol: str, period_days: int) -> BacktestResult | None:
    result = cached_train(symbol, period_days)
    if result is None:
        return None
    model, engineer, labeled_df = result

    ce       = ConfirmationEngine()
    strategy = RegimeStrategy(ce, allow_short=False)
    bt       = Backtester(periods_per_year=8760 if symbol == "BTC-USD" else 252)
    return bt.run(labeled_df, strategy, symbol)


# ── Helpers ───────────────────────────────────────────────────────────

def regime_color_list(regimes: pd.Series) -> list[str]:
    return [REGIME_COLORS.get(r, "#CCCCCC") for r in regimes]


def candlestick_with_regime(labeled_df: pd.DataFrame) -> go.Figure:
    """Candlestick chart with coloured vertical regime bands."""
    fig = go.Figure()

    # Regime background bands
    regimes = labeled_df["regime"]
    times   = labeled_df.index

    prev_regime = regimes.iloc[0]
    band_start  = times[0]

    for i in range(1, len(times)):
        if regimes.iloc[i] != prev_regime or i == len(times) - 1:
            color = REGIME_COLORS.get(prev_regime, "#CCCCCC")
            fig.add_vrect(
                x0=str(band_start),
                x1=str(times[i]),
                fillcolor=color,
                opacity=0.15,
                line_width=0,
            )
            band_start  = times[i]
            prev_regime = regimes.iloc[i]

    # Candlestick
    fig.add_trace(go.Candlestick(
        x    = labeled_df.index,
        open = labeled_df["open"],
        high = labeled_df["high"],
        low  = labeled_df["low"],
        close= labeled_df["close"],
        name = "Price",
    ))

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=500,
        title="Price + Regime Overlay",
    )
    return fig


def equity_curve_chart(result: BacktestResult) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x    = result.equity_curve.index,
        y    = result.equity_curve.values,
        mode = "lines",
        name = "Portfolio",
        line = dict(color="#1f77b4", width=2),
    ))
    fig.update_layout(
        title  = "Equity Curve",
        yaxis_title = "Portfolio Value ($)",
        height = 400,
    )
    return fig


def regime_prob_bar(model: RegimeHMM, X_last: np.ndarray) -> go.Figure:
    proba      = model.predict_proba(X_last)[-1]
    labels     = [model._state_to_regime[i] for i in range(len(proba))]
    colors_map = [REGIME_COLORS.get(l, "#CCCCCC") for l in labels]

    fig = go.Figure(go.Bar(
        x=labels, y=proba,
        marker_color=colors_map,
        text=[f"{p:.1%}" for p in proba],
        textposition="outside",
    ))
    fig.update_layout(
        title       = "Regime Probability Distribution",
        yaxis_title = "Probability",
        yaxis_range = [0, 1],
        height      = 350,
    )
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Settings")
selected_symbol = st.sidebar.selectbox(
    "Asset",
    list(ASSETS.keys()),
    index=0,
)
period_days = st.sidebar.slider("History (days)", 90, 730, 365)

# Credential warnings
if not ALPACA_API_KEY or not ALPACA_API_SECRET:
    st.sidebar.warning(
        "⚠️ ALPACA_API_KEY / ALPACA_API_SECRET not set. "
        "Set them in your .env file."
    )

st.title("📈 HMM Regime Detection Dashboard")

# ── Tabs ──────────────────────────────────────────────────────────────

tab_overview, tab_backtest, tab_live = st.tabs([
    "📊 Overview",
    "📉 Backtest",
    "🔴 Live Stream",
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ════════════════════════════════════════════════════════════════════
with tab_overview:
    train_result = cached_train(selected_symbol, period_days)

    if train_result is None:
        st.error("Failed to train model. Check data availability.")
    else:
        model, engineer, labeled_df = train_result

        # Current regime badge
        X_full          = engineer.transform(labeled_df)
        regime, conf    = model.current_regime(X_full)

        col_r, col_c, col_st = st.columns([1, 1, 2])
        col_r.metric("Current Regime",  regime.replace("_", " ").title())
        col_c.metric("Confidence",       f"{conf:.1%}")
        with col_st:
            _regime_badge(regime)

        st.plotly_chart(
            candlestick_with_regime(labeled_df.tail(500)),
            width="stretch",
        )

        st.subheader("Regime Statistics (full dataset)")
        stats = model.regime_stats(X_full)
        _html_table(
            stats.assign(
                mean_return=stats["mean_return"].map("{:.2%}".format),
                volatility=stats["volatility"].map("{:.2%}".format),
                frequency=stats["frequency"].map("{:.1%}".format),
                sharpe=stats["sharpe"].map("{:.2f}".format),
            )
        )

# ════════════════════════════════════════════════════════════════════
# TAB 2 — Backtest
# ════════════════════════════════════════════════════════════════════
with tab_backtest:
    bt_result = cached_backtest(selected_symbol, period_days)

    if bt_result is None:
        st.error("Backtest failed.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Return",     f"{bt_result.total_return:.1%}")
        col2.metric("Alpha vs B&H",     f"{bt_result.alpha_vs_bh:.1%}")
        col3.metric("Max Drawdown",     f"{bt_result.max_drawdown:.1%}")
        col4.metric("Sharpe Ratio",     f"{bt_result.sharpe_ratio:.2f}")

        col5, col6, col7 = st.columns(3)
        col5.metric("Trades",           str(bt_result.n_trades))
        col6.metric("Win Rate",         f"{bt_result.win_rate:.1%}")
        col7.metric("Avg Hold (bars)",  f"{bt_result.avg_hold_periods:.1f}")

        st.plotly_chart(equity_curve_chart(bt_result), width="stretch")

        if len(bt_result.trade_log) > 0:
            st.subheader("Trade Log")
            display_cols = [
                "entry_price", "exit_price", "position",
                "return", "hold_periods", "exit_reason",
            ]
            show_cols = [c for c in display_cols if c in bt_result.trade_log.columns]
            tl = bt_result.trade_log[show_cols].copy()
            for col, fmt in [("entry_price", "{:.2f}"), ("exit_price", "{:.2f}"), ("return", "{:.2%}")]:
                if col in tl.columns:
                    tl[col] = tl[col].map(fmt.format)
            _html_table(tl)

            # Win rate pie chart
            wins   = int((bt_result.trade_log["return"] > 0).sum())
            losses = bt_result.n_trades - wins
            pie_fig = go.Figure(go.Pie(
                labels=["Wins", "Losses"],
                values=[wins, losses],
                marker_colors=["#008000", "#FF0000"],
                hole=0.4,
            ))
            pie_fig.update_layout(title="Win / Loss Distribution", height=300)
            st.plotly_chart(pie_fig, width="stretch")
        else:
            st.info("No trades were generated in this backtest.")

# ════════════════════════════════════════════════════════════════════
# Fragment: live price feed (auto-refreshes every 5 s independently)
# ════════════════════════════════════════════════════════════════════
@st.fragment(run_every=5)
def _live_stream_panel() -> None:
    """Only this block re-runs every 5 s — the rest of the page stays interactive."""
    client: CryptoStreamClient | None = st.session_state.get("stream_client")
    if client is None or not client.is_running:
        st.info("⏳ Waiting for first bar from Alpaca stream…")
        return

    bars_df      = client.get_bars()
    latest_price = client.latest_price()
    n_bars       = client.bar_count()

    if latest_price is not None:
        st.metric("Latest BTC/USD", f"${latest_price:,.2f}")

    if not bars_df.empty:
        display = bars_df.tail(60)
        fig_live = go.Figure(go.Candlestick(
            x    = display.index,
            open = display["open"],
            high = display["high"],
            low  = display["low"],
            close= display["close"],
            name = "BTC/USD live",
        ))
        fig_live.update_layout(
            title                    = "Live 1-min Bars (last 60)",
            xaxis_rangeslider_visible= False,
            height                   = 380,
        )
        st.plotly_chart(fig_live, width="stretch")

        st.subheader("Last 15 Bars")
        last15 = bars_df.tail(15).copy()
        for col in ("open", "high", "low", "close"):
            last15[col] = last15[col].map("${:,.2f}".format)
        last15["volume"] = last15["volume"].map("{:,.4f}".format)
        _html_table(last15)
        st.caption(f"Bars received this session: {n_bars}")
    else:
        st.info("⏳ Waiting for first bar from Alpaca stream…")


# ════════════════════════════════════════════════════════════════════
# TAB 3 — Live BTC/USD Stream
# ════════════════════════════════════════════════════════════════════
with tab_live:
    st.subheader("🔴 Live BTC/USD — Alpaca WebSocket Stream")
    st.caption(f"Feed: `{ALPACA_STREAM_URL}`")

    # ── Session-state lifecycle for the stream client ─────────────
    if "stream_client" not in st.session_state:
        st.session_state["stream_client"] = None

    client: CryptoStreamClient | None = st.session_state["stream_client"]
    stream_active = client is not None and client.is_running

    col_start, col_stop, col_status = st.columns([1, 1, 3])

    if col_start.button("▶ Start Stream", disabled=stream_active, key="btn_start"):
        if not ALPACA_API_KEY or not ALPACA_API_SECRET:
            st.error("Alpaca credentials not set — add them to your .env file.")
        else:
            new_client = CryptoStreamClient(ALPACA_API_KEY, ALPACA_API_SECRET)
            new_client.start()
            st.session_state["stream_client"] = new_client
            st.rerun()

    if col_stop.button("⏹ Stop", disabled=not stream_active, key="btn_stop"):
        if client:
            client.stop()
        st.session_state["stream_client"] = None
        st.rerun()

    if stream_active:
        col_status.success("🟢 Connected — receiving 1-min BTC/USD bars")
    else:
        col_status.info("⚫ Stream stopped")

    st.divider()

    # ── Regime panel (from cached hourly model) ───────────────────
    train_result = cached_train("BTC-USD", period_days)
    if train_result is not None:
        model, eng, labeled_df = train_result
        X_full = eng.transform(labeled_df)
        regime, conf = model.current_regime(X_full)

        c1, c2 = st.columns(2)
        with c1:
            _regime_badge(regime, conf)
        c2.metric("Confidence", f"{conf:.1%}")
        st.caption("⏱ Regime is based on the latest hourly bars via REST API.")
        st.plotly_chart(regime_prob_bar(model, X_full), width="stretch")

    st.divider()

    # ── Live price feed (auto-refreshes every 5 s as a fragment) ─
    if stream_active:
        _live_stream_panel()
    else:
        st.info("Click **▶ Start Stream** to connect to the Alpaca WebSocket.")
