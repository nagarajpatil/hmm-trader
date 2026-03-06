# HMM Trader — BTC/USD Regime Detection

A standalone Phase-A system that uses a 7-state Gaussian Hidden Markov Model to detect
market regimes (strong\_bull → crash) on BTC/USD hourly data from Alpaca Markets.
Includes a live Streamlit dashboard with real-time WebSocket streaming.

---

## Quick Start

```bash
# 1. Copy and fill in your credentials
cp .env.example .env   # edit with your Alpaca keys

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run tests
python -m pytest tests/ -q

# 4. Launch dashboard
python -m streamlit run dashboard/app.py --server.port 8501
```

---

## Project Structure

```
config.py                  — central constants (symbols, colours, paths)
data/loader.py             — Alpaca REST + WebSocket stream client
features/engineer.py       — 9-feature engineering + StandardScaler
models/hmm_model.py        — GaussianHMM wrapper (fit/predict/save/load)
strategy/regime_strategy.py — long/short signals from regime labels
strategy/confirmations.py  — confirmation filters (RSI, momentum)
risk/risk_manager.py       — position sizing, halt logic, stop-loss
backtest/backtester.py     — walk-forward equity curve + metrics
dashboard/app.py           — Streamlit UI (Overview / Backtest / Live Stream)
saved_models/              — date-stamped .pkl files (auto-created)
tests/                     — 115 unit tests (all mocked, no live API calls)
```

---

## Environment Variables

Create a `.env` file (never commit it — it is in `.gitignore`):

```
ALPACA_API_KEY=your_key_here
ALPACA_API_SECRET=your_secret_here
PAPER_TRADING=true
```

---

## TODO — Action Required (cannot be automated)

- [ ] **Rotate Alpaca credentials** — the original API key/secret were exposed in
      conversation history. Log in to [app.alpaca.markets](https://app.alpaca.markets)
      → API Keys → regenerate, then update `.env`.

- [ ] **Add secrets to GitHub** — go to repo Settings → Secrets and variables →
      Actions → add `ALPACA_API_KEY` and `ALPACA_API_SECRET` so the CI workflow
      (`.github/workflows/ci.yml`) can run tests on push.

- [ ] **Install real pyarrow on non-ARM64 machines** — the stub at
      `site-packages/pyarrow/` is only needed on Windows ARM64 (no official wheel).
      On any other machine (CI Ubuntu, cloud server): uninstall the stub and
      `pip install pyarrow` normally.

- [ ] **Schedule daily retraining** (optional) — add a Windows Task Scheduler entry
      or cron job to clear and rebuild the saved model each night so regime labels
      stay current without manual restarts:
      ```
      python -c "from dashboard.app import cached_train; cached_train.clear(); cached_train('BTC-USD', 730)"
      ```

---

## Architecture Notes (Phase A → Phase B)

This is **Phase A** — a standalone service.  
**Phase B** integrates `RegimeHMM` into OpenEXI as a third signal source in the
"Think" layer (`RegimeDetector` → `MasterAgent` → HMM-gated `BoxTrade`).

The clean interface for Phase B:

```python
regime, confidence = model.current_regime(X)   # e.g. ("bull", 0.87)
```
