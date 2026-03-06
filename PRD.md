Here is your complete architecture and implementation prompt set.

---

## PHASE A — IMPLEMENTATION STATUS (Complete)

> **All Phase A sessions are fully implemented and tested.**
> 115/115 unit tests passing. Dashboard live on Streamlit.
> This section documents the exact implemented state for Phase B hand-off.

---

### Phase A Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                      HMM TRADER  —  Phase A                         │
│                   Standalone BTC/USD System                          │
└─────────────────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────────────────┐
  │  DATA LAYER                                                       │
  │                                                                   │
  │  ┌─────────────────────────┐   ┌──────────────────────────────┐  │
  │  │   MarketDataLoader      │   │   CryptoStreamClient         │  │
  │  │   data/loader.py        │   │   data/loader.py             │  │
  │  │                         │   │                              │  │
  │  │  • Alpaca REST API      │   │  • Alpaca WebSocket          │  │
  │  │    /v1beta3/crypto/us   │   │    wss://stream.data.        │  │
  │  │  • BTC/USD hourly bars  │   │    alpaca.markets/           │  │
  │  │  • 730-day history      │   │    v1beta3/crypto/us         │  │
  │  │  • DatetimeIndex UTC    │   │  • Daemon thread             │  │
  │  │  • fetch(symbol)        │   │  • deque(maxlen=500)         │  │
  │  │  • fetch_multi(symbols) │   │  • Exponential backoff       │  │
  │  │  • DataLoadError raised │   │  • Thread-safe Lock          │  │
  │  │    on failure           │   │  • start()/stop()            │  │
  │  └────────────┬────────────┘   └──────────────────────────────┘  │
  └───────────────┼──────────────────────────────────────────────────┘
                  │ OHLCV DataFrame (UTC DatetimeIndex)
                  ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  FEATURE ENGINEERING LAYER                                        │
  │                                                                   │
  │  ┌──────────────────────────────────────────────────────────┐    │
  │  │   FeatureEngineer   features/engineer.py                 │    │
  │  │                                                           │    │
  │  │  compute(df) → 9 features (no look-ahead):               │    │
  │  │    1. log_return      = log(close_t / close_{t-1})       │    │
  │  │    2. range_norm      = (high - low) / close             │    │
  │  │    3. volume_change   = log(volume_t / volume_{t-1})     │    │
  │  │    4. volatility_5    = rolling std(log_return, 5)       │    │
  │  │    5. volatility_20   = rolling std(log_return, 20)      │    │
  │  │    6. momentum_5      = close / close.shift(5) - 1       │    │
  │  │    7. momentum_20     = close / close.shift(20) - 1      │    │
  │  │    8. rsi_14          = RSI(14) / 100  → [0, 1]          │    │
  │  │    9. volume_ma_ratio = volume / volume.rolling(20).mean │    │
  │  │                                                           │    │
  │  │  train_test_split(df, 0.70) → time-based, never random   │    │
  │  │  fit_scaler(train_df) → StandardScaler on train only     │    │
  │  │  transform(df) → np.ndarray (zero-mean, unit-variance)   │    │
  │  └──────────────────────────────┬───────────────────────────┘    │
  └─────────────────────────────────┼────────────────────────────────┘
                                    │ np.ndarray (n_samples, 9)
                                    ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  MODEL LAYER                                                      │
  │                                                                   │
  │  ┌──────────────────────────────────────────────────────────┐    │
  │  │   RegimeHMM   models/hmm_model.py                        │    │
  │  │                                                           │    │
  │  │  hmmlearn.GaussianHMM  n_states=7  covariance=full       │    │
  │  │                                                           │    │
  │  │  7 Regimes (sorted by mean log_return descending):       │    │
  │  │    0 → strong_bull   (highest mean return)               │    │
  │  │    1 → bull                                              │    │
  │  │    2 → neutral_bull                                      │    │
  │  │    3 → neutral                                           │    │
  │  │    4 → neutral_bear                                      │    │
  │  │    5 → bear                                              │    │
  │  │    6 → crash         (lowest mean return)               │    │
  │  │                                                           │    │
  │  │  fit(X_train, symbol, train_end_date)                    │    │
  │  │  predict(X) → list[str]                                  │    │
  │  │  predict_proba(X) → np.ndarray (n,7)                    │    │
  │  │  current_regime(X) → (regime_label, confidence)         │    │
  │  │  ── PHASE B INTEGRATION POINT ──────────────────────►   │    │
  │  │  regime_stats(X) → DataFrame                            │    │
  │  │  save(path) / load(path) via joblib                     │    │
  │  │  is_fitted: bool  (property)                            │    │
  │  │                                                           │    │
  │  │  Persistence: saved_models/BTC-USD_YYYYMMDD.pkl         │    │
  │  │  Retrains once per calendar day (date-stamped file)     │    │
  │  └──────────────────────────────┬───────────────────────────┘    │
  └─────────────────────────────────┼────────────────────────────────┘
                                    │ regime label per bar
                                    ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  STRATEGY LAYER                                                   │
  │                                                                   │
  │  ┌─────────────────────────┐   ┌──────────────────────────────┐  │
  │  │  ConfirmationEngine     │   │   RegimeStrategy             │  │
  │  │  strategy/              │   │   strategy/                  │  │
  │  │  confirmations.py       │   │   regime_strategy.py         │  │
  │  │                         │   │                              │  │
  │  │  8 factors:             │   │  Regime → Signal:            │  │
  │  │  • rsi_not_overbought   │   │  strong_bull  → LONG (7/8)  │  │
  │  │  • momentum_positive    │   │  bull         → LONG (7/8)  │  │
  │  │  • volatility_acceptable│   │  neutral_bull → LONG (6/8)  │  │
  │  │  • volume_confirming    │   │  neutral      → FLAT        │  │
  │  │  • adx_trending         │   │  neutral_bear → FLAT+exit   │  │
  │  │  • macd_positive        │   │  bear         → SHORT/FLAT  │  │
  │  │  • price_above_ma       │   │  crash        → FLAT+exit   │  │
  │  │  • regime_not_extreme   │   │                              │  │
  │  │                         │   │  signal(row, regime, pos)   │  │
  │  │  check_all() → (bool,   │   │    → (target_pos, reason)   │  │
  │  │    passed[], failed[])  │   │  should_exit() → (bool,     │  │
  │  └─────────────┬───────────┘   │    reason)                  │  │
  │                └───────────────┴──────────────┬───────────────┘  │
  └──────────────────────────────────────────────┼───────────────────┘
                                                  │ (target_pos, reason)
                                                  ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  RISK & EXECUTION LAYER                                           │
  │                                                                   │
  │  ┌──────────────────────────────────────────────────────────┐    │
  │  │   RiskManager   risk/risk_manager.py                     │    │
  │  │                                                           │    │
  │  │  RiskConfig defaults:                                    │    │
  │  │    max_leverage          = 2.5                           │    │
  │  │    max_daily_loss_pct    = 0.05  (5%)                    │    │
  │  │    max_drawdown_halt_pct = 0.15  (15%)                   │    │
  │  │    position_size_pct     = 0.95  (95% of capital)        │    │
  │  │    stop_loss_pct         = 0.03  (3% per trade)          │    │
  │  │    trailing_stop_pct     = None  (disabled)              │    │
  │  │                                                           │    │
  │  │  Regime scale factors:                                   │    │
  │  │    strong_bull=1.0  bull=0.8  neutral_bull=0.5           │    │
  │  │    neutral=0.0  neutral_bear=0.0  bear=0.5  crash=0.0   │    │
  │  │                                                           │    │
  │  │  position_size(capital, price, leverage, regime)         │    │
  │  │  should_halt(daily_pnl_pct, drawdown_pct)                │    │
  │  │  apply_stop_loss(entry_px, current_px, pos, high_px)     │    │
  │  └──────────────────────────────────────────────────────────┘    │
  └──────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  BACKTEST LAYER                                                   │
  │                                                                   │
  │  ┌──────────────────────────────────────────────────────────┐    │
  │  │   Backtester   backtest/backtester.py                    │    │
  │  │                                                           │    │
  │  │  Bar-by-bar sequential simulation:                       │    │
  │  │    • Enter/exit at close[t] (no look-ahead)              │    │
  │  │    • commission_pct = 0.001 (0.1%)                       │    │
  │  │    • slippage_pct   = 0.0005 (0.05%)                     │    │
  │  │    • cooldown_periods = 48 bars post-exit                │    │
  │  │    • min_hold_periods = 4 bars (hysteresis)              │    │
  │  │    • periods_per_year = 8760 (hourly BTC)               │    │
  │  │                                                           │    │
  │  │  BacktestResult:                                         │    │
  │  │    total_return, alpha_vs_bh, sharpe_ratio               │    │
  │  │    max_drawdown, win_rate, n_trades                      │    │
  │  │    avg_trade_return, avg_hold_periods                    │    │
  │  │    equity_curve (pd.Series), trade_log (pd.DataFrame)   │    │
  │  │    regime_overlay (pd.Series)                           │    │
  │  └──────────────────────────────────────────────────────────┘    │
  └──────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
  ┌──────────────────────────────────────────────────────────────────┐
  │  DASHBOARD LAYER                                                  │
  │   dashboard/app.py — Streamlit 1.41  — http://localhost:8501     │
  │                                                                   │
  │  ┌─────────────────┐ ┌─────────────────┐ ┌───────────────────┐  │
  │  │  Tab: Overview  │ │  Tab: Backtest  │ │ Tab: Live Stream  │  │
  │  │                 │ │                 │ │                   │  │
  │  │ • Regime badge  │ │ • Equity curve  │ │ CryptoStreamClient│  │
  │  │   (luminance-   │ │   (Plotly)      │ │ • Start/Stop      │  │
  │  │   adjusted text)│ │ • 4 KPI metrics │ │   buttons         │  │
  │  │ • Candlestick + │ │ • Trade log     │ │ • Auto-refresh    │  │
  │  │   regime bands  │ │   HTML table    │ │   @st.fragment    │  │
  │  │   (Plotly)      │ │ • Win rate      │ │   run_every=5s    │  │
  │  │ • Regime stats  │ │   donut chart   │ │ • Price ticker    │  │
  │  │   HTML table    │ │                 │ │ • Bar count       │  │
  │  └─────────────────┘ └─────────────────┘ └───────────────────┘  │
  │                                                                   │
  │  Key implementation notes:                                        │
  │  • st.table() replaced with _html_table() — bypasses Arrow IPC   │
  │    (required on Windows ARM64 where pyarrow is a stub)           │
  │  • @st.cache_data on fetch, features, train, backtest            │
  │  • Model loaded from disk if today's .pkl exists (no retrain)    │
  │  • pd.options.future.infer_string = False guard at top           │
  └──────────────────────────────────────────────────────────────────┘
```

---

### Phase A → Phase B Integration Contract

The single integration point for Phase B is `RegimeHMM.current_regime()`:

```python
# Instantiate once at service startup
from models.hmm_model import RegimeHMM
from features.engineer import FeatureEngineer

engineer = FeatureEngineer()
model = RegimeHMM()
model.load("saved_models/BTC-USD_YYYYMMDD.pkl")

# Call per tick / per bar in the OpenEXI Think layer
X = engineer.transform(featured_df)          # np.ndarray (n, 9)
regime, confidence = model.current_regime(X)  # e.g. ("bull", 0.87)

# Signal dict format expected by MasterAgent (Phase B):
signal = {
    "source":     "hmm",
    "regime":     regime,        # str: one of 7 labels
    "confidence": confidence,    # float: 0.0–1.0
    "timestamp":  datetime.utcnow().isoformat(),
}
```

### Platform Notes for Phase B

| Constraint | Detail |
|---|---|
| Python | 3.11.9 ARM64 (Windows dev) / 3.11 x64 (CI/Linux prod) |
| pyarrow | Stub on Windows ARM64 — real wheel on Linux/CI |
| pandas guard | `pd.options.future.infer_string = False` before any pandas import |
| Model size | `GaussianHMM` 7-state = ~50 KB joblib file (well under 5 MB budget) |
| Memory | hmmlearn + sklearn + numpy ≈ 180 MB — safe in 1 GiB container |
| No LLM | HMM code is pure Python/numpy — zero Azure OpenAI calls |
| Feature flag | Wrap all Phase B HMM code in `settings.hmm_enabled` (default False) |

---

## Architecture Overview

### How HMM Fits Into OpenEXI

```
Current OpenEXI Loop:          After HMM Integration:
─────────────────────          ──────────────────────
Observe → Think → Plan         Observe → HMM Regime → Think → Plan
         ↑                              ↑
    LSTM + TimesFM                LSTM + TimesFM + HMM
    (price prediction)            (price + regime prediction)
```

The HMM becomes a **third signal source** in the Think layer. MasterAgent already ensembles LSTM and TimesFM — HMM adds regime context that gates which strategy is active. Box Trade only runs in `bull`/`chop` regimes. A new `HMMStrategy` runs in `bear`/`crash` regimes (short bias or cash).

### Two-Phase Plan

```
Phase A — Standalone (5 sessions)
  Session 1: Data pipeline + feature engineering
  Session 2: HMM model (train, label, persist)
  Session 3: Strategy layer + backtester
  Session 4: Risk management + leverage simulation
  Session 5: Dashboard (Streamlit)

Phase B — OpenEXI Integration (4 sessions)
  Session 6: HMM as SK plugin + RegimeDetector service
  Session 7: MasterAgent HMM ensemble
  Session 8: HMM-gated Box Trade + new HMMStrategy
  Session 9: Frontend regime overlay + ARCHITECTURE.md
```

### Standalone Project Structure
```
hmm-trader/
├── data/
│   └── loader.py          # Yahoo Finance fetcher
├── models/
│   └── hmm_model.py       # GaussianHMM wrapper + persistence
├── features/
│   └── engineer.py        # returns, range, volume, volatility
├── strategy/
│   ├── regime_strategy.py # 7-regime strategy dispatcher
│   └── confirmations.py   # 8-factor confirmation engine
├── backtest/
│   └── backtester.py      # vectorized backtest + metrics
├── risk/
│   └── risk_manager.py    # leverage, cooldown, drawdown
├── dashboard/
│   └── app.py             # Streamlit dashboard
├── tests/
│   └── test_*.py
├── notebooks/
│   └── exploration.ipynb  # Colab-style exploration
└── requirements.txt
```

---

## PHASE A — Standalone Implementation Prompt

```
## HMM Trading Model — Standalone Implementation

You are building a Hidden Markov Model regime-detection trading
system in Python. The system detects 7 market regimes, layers
strategy confirmations on top, and backtests across BTC,
IBIT, GBTC, SPY, and QQQ.

This is a standalone Python project — NOT inside OpenEXI yet.
Integration into OpenEXI happens in Phase B.

Reference document: The HMM Trading Model specification below.

---

## SESSION RULES (Non-Negotiable)

1. READ BEFORE WRITE
   Before every task read every existing file in the project.
   Use file reading tools. Do not guess at existing code.

2. FINANCIAL MATH RULES
   - Returns: always log returns (np.log(close/close.shift(1)))
     NOT simple returns — log returns are additive and
     normally distributed (required for Gaussian HMM)
   - Sharpe: annualize by sqrt(252) for daily, sqrt(8760)
     for hourly
   - Max drawdown: peak-to-trough on equity curve,
     expressed as positive percentage
   - Never use look-ahead bias — features computed only
     from data available at time t
   - Train/test split: always time-based (never random)
     Use first 70% for training, last 30% for out-of-sample

3. HMM LIBRARY
   Use hmmlearn.GaussianHMM exclusively.
   pip install hmmlearn scikit-learn pandas numpy
       yfinance streamlit plotly joblib

4. REGIME LABELS
   After fitting, label regimes by their mean return:
   - Sort states by mean_return descending
   - State 0 (highest mean): "strong_bull"
   - State 1: "bull"
   - State 2: "neutral_bull"
   - State 3: "neutral"  (or "chop")
   - State 4: "neutral_bear"
   - State 5: "bear"
   - State 6 (lowest mean): "crash"
   This ensures regime labels are consistent across
   retraining runs.

5. ANTI-OVERFITTING
   - Never optimize parameters on the full dataset
   - All parameter tuning on train set only
   - Report both in-sample and out-of-sample metrics
   - Flag if out-of-sample Sharpe < 0.3 × in-sample Sharpe

6. TEST-FIRST
   Write test before implementation for every task.
   All tests must use mocked data — no live API calls in tests.

7. DONE MEANS
   Code written + tests passing + metrics printed to console
   + no look-ahead bias (verified by time-split check)

---

## SESSION 1 — Data Pipeline + Feature Engineering

Files to create:
  data/loader.py
  features/engineer.py
  tests/test_loader.py
  tests/test_engineer.py

### Task 1.1 — Data Loader

File: data/loader.py
Class: MarketDataLoader

```python
class MarketDataLoader:
    SUPPORTED_ASSETS = {
        "BTC-USD": {"type": "crypto", "interval": "1h"},
        "IBIT":    {"type": "etf",    "interval": "1h"},
        "GBTC":    {"type": "etf",    "interval": "1h"},
        "SPY":     {"type": "etf",    "interval": "1d"},
        "QQQ":     {"type": "etf",    "interval": "1d"},
    }

    def fetch(
        self,
        symbol: str,
        period_days: int = 730,
        interval: str | None = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV via yfinance.
        Returns: DataFrame with columns
          [open, high, low, close, volume, symbol]
          Index: DatetimeIndex UTC-aware
        Validates: no NaNs, minimum 500 rows
        On failure: raises DataLoadError with clear message
        """

    def fetch_multi(
        self,
        symbols: list[str],
        period_days: int = 730,
    ) -> dict[str, pd.DataFrame]:
        """Fetch all symbols. Returns dict[symbol → DataFrame]."""
```

Tests (test_loader.py):
- fetch returns DataFrame with correct columns
- fetch raises DataLoadError for unknown symbol
- fetch result has DatetimeIndex
- fetch validates minimum row count (< 500 → error)
- fetch_multi returns correct symbols as keys
- All yfinance calls mocked (no live API in tests)

### Task 1.2 — Feature Engineering

File: features/engineer.py
Class: FeatureEngineer

Features to compute (all at time t using only data ≤ t):

```python
class FeatureEngineer:
    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Input: OHLCV DataFrame
        Output: DataFrame with these features (NaN rows dropped):

        1. log_return     = log(close_t / close_{t-1})
        2. range_norm     = (high - low) / close   (normalized range)
        3. volume_change  = log(volume_t / volume_{t-1})
        4. volatility_5   = rolling std of log_return, window=5
        5. volatility_20  = rolling std of log_return, window=20
        6. momentum_5     = close / close.shift(5) - 1
        7. momentum_20    = close / close.shift(20) - 1
        8. rsi_14         = RSI(close, 14) / 100  (scaled 0-1)
        9. volume_ma_ratio = volume / volume.rolling(20).mean()

        All features scaled to zero-mean, unit-variance
        using StandardScaler fitted on TRAINING DATA ONLY.
        Store scaler separately — never refit on test data.
        """

    def fit_scaler(self, train_df: pd.DataFrame) -> None:
        """Fit StandardScaler on training features. Call once."""

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Apply fitted scaler. Raises if fit_scaler not called."""

    def train_test_split(
        self,
        df: pd.DataFrame,
        train_pct: float = 0.70,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Time-based split. Never random.
        train = first 70% rows, test = last 30%.
        """
```

Tests (test_engineer.py):
- compute returns all 9 feature columns
- No NaN values in output after compute
- log_return computed correctly (manual check)
- train_test_split is time-ordered (train ends before test starts)
- transform raises if fit_scaler not called first
- Scaler fit on train only — verify test rows not used in fit
- volatility_5 uses only past 5 returns (no look-ahead)
- RSI scaled to [0,1] range

---

## SESSION 2 — HMM Model

Files to create:
  models/hmm_model.py
  tests/test_hmm_model.py

File: models/hmm_model.py
Class: RegimeHMM

```python
class RegimeHMM:
    N_STATES = 7

    REGIME_LABELS = [
        "strong_bull", "bull", "neutral_bull",
        "neutral", "neutral_bear", "bear", "crash"
    ]

    def __init__(
        self,
        n_states: int = 7,
        n_iter: int = 100,
        covariance_type: str = "full",
        random_state: int = 42,
    ):
        self._model: GaussianHMM | None = None
        self._state_to_regime: dict[int, str] = {}
        self._trained_on: str | None = None  # symbol
        self._train_end_date: date | None = None

    def fit(
        self,
        X: np.ndarray,
        symbol: str,
        train_end_date: date,
    ) -> "RegimeHMM":
        """
        Fit GaussianHMM on feature matrix X.
        After fitting, label states by mean log_return
        (column 0 of X assumed to be log_return):
          Sort states by means_[state, 0] descending.
          Map sorted index → REGIME_LABELS.
        Store symbol and train_end_date for metadata.
        Returns self.
        """

    def predict(self, X: np.ndarray) -> list[str]:
        """
        Predict regime label for each row of X.
        Returns list of regime label strings.
        Raises if model not fitted.
        """

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return posterior probabilities shape (n_samples, n_states).
        Use model.predict_proba(X).
        """

    def current_regime(self, X: np.ndarray) -> tuple[str, float]:
        """
        Regime of the LAST row of X.
        Returns (regime_label, confidence_probability).
        """

    def regime_stats(self, X: np.ndarray) -> pd.DataFrame:
        """
        Summary table: for each regime label:
          - mean_return (annualized, assume hourly: ×8760)
          - volatility  (annualized)
          - frequency   (% of samples in this regime)
          - sharpe      (mean/std * sqrt(8760))
        """

    def save(self, path: str) -> None:
        """Pickle model + metadata to path."""

    def load(self, path: str) -> "RegimeHMM":
        """Load from pickle. Validate metadata present."""

    def metadata(self) -> dict:
        """Return dict with: symbol, train_end_date,
           n_states, covariance_type, state_mapping."""
```

Training wrapper:

```python
def train_hmm(
    symbol: str,
    period_days: int = 730,
    n_states: int = 7,
    save_path: str | None = None,
) -> tuple[RegimeHMM, FeatureEngineer, pd.DataFrame]:
    """
    Full training pipeline:
    1. Load data via MarketDataLoader
    2. Engineer features via FeatureEngineer
    3. Train/test split (70/30)
    4. Fit scaler on train only
    5. Transform train features
    6. Fit RegimeHMM on train features
    7. Predict regimes on full dataset
    8. Print regime_stats()
    9. Optionally save model
    Returns: (model, engineer, labeled_df)
    labeled_df has original OHLCV + all features + regime column
    """
```

Tests (test_hmm_model.py):
- fit returns self (chainable)
- predict returns list of valid regime label strings
- predict length matches input rows
- predict raises if model not fitted
- regime labels sorted by mean return (strong_bull highest)
- current_regime returns (str, float) with confidence in [0,1]
- save then load returns model with same metadata
- regime_stats returns DataFrame with all 4 columns
- train_end_date stored in metadata after fit
- All data loading mocked with synthetic OHLCV

---

## SESSION 3 — Strategy Layer + Backtester

Files to create:
  strategy/confirmations.py
  strategy/regime_strategy.py
  backtest/backtester.py
  tests/test_strategy.py
  tests/test_backtester.py

### Task 3.1 — Confirmation Engine

File: strategy/confirmations.py
Class: ConfirmationEngine

```python
class ConfirmationEngine:
    """
    8-factor confirmation system.
    A trade is only taken when N of 8 factors confirm.
    Default: 7 of 8 required for entry.
    """

    def check_all(
        self,
        row: pd.Series,
        regime: str,
        required: int = 7,
    ) -> tuple[bool, list[str], list[str]]:
        """
        Returns:
          (confirmed, passed_factors, failed_factors)
        """

    # The 8 factors:
    def _rsi_not_overbought(self, row) -> bool:
        """RSI < 90 (using rsi_14 feature scaled 0-1 → < 0.90)"""

    def _momentum_positive(self, row) -> bool:
        """momentum_5 > 0"""

    def _volatility_acceptable(self, row) -> bool:
        """volatility_5 < 2 × volatility_20
           (current vol not more than 2x baseline)"""

    def _volume_confirming(self, row) -> bool:
        """volume_ma_ratio > 1.0 (above average volume)"""

    def _adx_trending(self, row) -> bool:
        """
        Approximate ADX using range_norm:
        range_norm > rolling 20-period median range_norm
        (surrogate for trend strength)
        """

    def _macd_positive(self, row) -> bool:
        """momentum_20 > momentum_5
           (longer momentum stronger than short = MACD-like)"""

    def _price_above_ma(self, row) -> bool:
        """close > close.rolling(20).mean()
           Requires close_ma_20 pre-computed in features"""

    def _regime_not_extreme_fear(self, row, regime) -> bool:
        """regime not in ["crash", "bear"]"""
```

### Task 3.2 — Regime Strategy Dispatcher

File: strategy/regime_strategy.py
Class: RegimeStrategy

```python
class RegimeStrategy:
    """
    Dispatches entry/exit decisions based on regime.

    Regime → Signal mapping:
      strong_bull:  LONG  (7/8 confirmations required)
      bull:         LONG  (7/8 confirmations required)
      neutral_bull: LONG  (6/8 confirmations required, smaller size)
      neutral:      FLAT  (no new positions)
      neutral_bear: FLAT  (close longs if any open)
      bear:         SHORT (or FLAT if short not supported)
      crash:        FLAT  (close all, capital preservation)
    """

    def __init__(
        self,
        confirmation_engine: ConfirmationEngine,
        allow_short: bool = False,
        min_confirmations: dict[str, int] | None = None,
    ):
        ...

    def signal(
        self,
        row: pd.Series,
        regime: str,
        current_position: int,  # -1, 0, 1
    ) -> tuple[int, str]:
        """
        Returns: (target_position, reason)
        target_position: -1=short, 0=flat, 1=long
        reason: human-readable string
        """

    def should_exit(
        self,
        current_position: int,
        current_regime: str,
        entry_regime: str,
    ) -> tuple[bool, str]:
        """
        Exit immediately if regime flips from bullish to
        neutral_bear, bear, or crash.
        Returns (should_exit, reason).
        """
```

### Task 3.3 — Backtester

File: backtest/backtester.py
Class: Backtester

```python
class BacktestResult:
    total_return: float          # e.g. 0.65 = 65%
    alpha_vs_bh: float           # vs buy-and-hold
    sharpe_ratio: float          # annualized
    max_drawdown: float          # positive number e.g. 0.41 = 41%
    win_rate: float              # fraction of profitable trades
    n_trades: int
    avg_trade_return: float
    avg_hold_periods: float      # average bars held
    equity_curve: pd.Series      # portfolio value over time
    trade_log: pd.DataFrame      # every trade with entry/exit/pnl
    regime_overlay: pd.Series    # regime label per bar

class Backtester:
    def __init__(
        self,
        initial_capital: float = 100_000.0,
        leverage: float = 1.0,           # 1.0 = no leverage
        cooldown_periods: int = 48,      # bars to wait after exit
        min_hold_periods: int = 4,       # bars minimum hold (hysteresis)
        commission_pct: float = 0.001,   # 0.1% per trade
        slippage_pct: float = 0.0005,    # 0.05% per trade
    ):
        ...

    def run(
        self,
        labeled_df: pd.DataFrame,   # OHLCV + features + regime
        strategy: RegimeStrategy,
        symbol: str,
    ) -> BacktestResult:
        """
        Vectorized backtest loop.
        Rules:
        - Enter on bar CLOSE (not open — avoids look-ahead)
        - Apply leverage to position size
        - Apply commission and slippage on entry and exit
        - Enforce cooldown_periods after any exit
        - Enforce min_hold_periods (hysteresis)
        - Track equity curve as portfolio value per bar
        - Calculate all BacktestResult metrics
        """

    def _calc_sharpe(self, returns: pd.Series) -> float:
        """Annualized Sharpe. Handle zero std → return 0.0"""

    def _calc_max_drawdown(self, equity: pd.Series) -> float:
        """Peak-to-trough max drawdown."""

    def compare_to_buyhold(
        self, equity: pd.Series, prices: pd.Series
    ) -> float:
        """Alpha = strategy_return - buy_and_hold_return."""
```

Tests (test_backtester.py):
- BacktestResult fields all present and correct types
- Equity curve starts at initial_capital
- Cooldown correctly prevents re-entry for N bars
- Commission applied on entry AND exit
- Leverage multiplies position size correctly
- Max drawdown is always positive
- Sharpe returns 0.0 when returns are flat (no div-by-zero)
- trade_log has one row per trade with entry_price, exit_price
- Buy-and-hold alpha computed correctly (manual check)
- No look-ahead: signal uses close[t], trade enters at close[t]

---

## SESSION 4 — Risk Manager

Files to create:
  risk/risk_manager.py
  tests/test_risk_manager.py

```python
class RiskConfig:
    max_leverage: float = 2.5
    max_daily_loss_pct: float = 0.05    # 5% of capital
    max_drawdown_halt_pct: float = 0.15 # halt at 15% drawdown
    position_size_pct: float = 0.95     # use 95% of capital
    stop_loss_pct: float = 0.03         # 3% stop per trade
    trailing_stop_pct: float | None = None  # None = disabled
    aggressive_mode: bool = False

class RiskManager:
    def __init__(self, config: RiskConfig):
        ...

    def position_size(
        self,
        capital: float,
        price: float,
        leverage: float,
        regime: str,
    ) -> float:
        """
        Dollar amount to allocate.
        Scales down for weaker regimes:
          strong_bull: 100% of position_size_pct
          bull:         80%
          neutral_bull: 50%
        Applies leverage cap.
        """

    def should_halt(
        self,
        daily_pnl_pct: float,
        current_drawdown_pct: float,
    ) -> tuple[bool, str]:
        """
        Returns (True, reason) if:
        - daily_pnl_pct < -max_daily_loss_pct, OR
        - current_drawdown_pct > max_drawdown_halt_pct
        """

    def apply_stop_loss(
        self,
        entry_price: float,
        current_price: float,
        position: int,        # 1=long, -1=short
        highest_price: float, # for trailing stop
    ) -> tuple[bool, str]:
        """
        Check fixed stop_loss_pct and optional trailing stop.
        Returns (stop_triggered, reason).
        """

    def aggressive_variant(self) -> "RiskManager":
        """
        Returns new RiskManager with:
          leverage: 4.0
          position_size_pct: 0.98
          stop_loss_pct: 0.05
          trailing_stop_pct: 0.02
        """
```

Tests (test_risk_manager.py):
- position_size scales correctly per regime
- position_size never exceeds leverage cap
- should_halt True when daily loss > max_daily_loss_pct
- should_halt True when drawdown > max_drawdown_halt_pct
- apply_stop_loss triggers at correct price level
- trailing_stop triggers when price pulls back from peak
- aggressive_variant returns RiskManager with new params
- No division by zero when price = 0

---

## SESSION 5 — Streamlit Dashboard

File: dashboard/app.py

Tabs:
  1. Overview — regime chart, current regime badge, stats table
  2. Backtest — equity curve, trade log, metrics summary
  3. Multi-Asset — run backtest across all 5 symbols, compare
  4. Live Regime — fetch latest data, show current regime + confidence

```python
# Tab 1: Overview
st.title("HMM Regime Detection Dashboard")

# Symbol selector sidebar
symbol = st.sidebar.selectbox("Asset", list(ASSETS.keys()))
period = st.sidebar.slider("History (days)", 90, 730, 365)

# Current regime card
regime, confidence = model.current_regime(X_latest)
st.metric("Current Regime", regime, f"{confidence:.1%} confidence")

# Regime overlay chart (Plotly)
# Candlestick + color-coded regime background bands
# Colors: strong_bull=darkgreen, bull=green,
#         neutral_bull=lightgreen, neutral=gray,
#         neutral_bear=lightyellow, bear=orange, crash=red

# Regime stats table
st.dataframe(model.regime_stats(X_full))

# Tab 2: Backtest
st.subheader("Backtest Results")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Return", f"{result.total_return:.1%}")
col2.metric("Alpha vs B&H", f"{result.alpha_vs_bh:.1%}")
col3.metric("Max Drawdown", f"{result.max_drawdown:.1%}")
col4.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}")

# Equity curve (Plotly line chart)
# Trade log table (sortable)
# Win rate pie chart

# Tab 3: Multi-Asset
# Run all 5 symbols, display comparison table:
# Symbol | Return | Alpha | Drawdown | Sharpe | Trades | Win%

# Tab 4: Live Regime
# "Refresh" button → fetch latest 30 bars, predict current regime
# Show confidence bar per regime (probability distribution)
```

Dashboard requirements:
- All charts use Plotly (not matplotlib)
- Regime colors consistent across all charts
- Error handling: show st.error() if data fetch fails
- Caching: st.cache_data on data load and model training
- No hardcoded paths — use config.py for all paths

---

## SESSION 5 END-OF-PHASE CHECKLIST

1. ANTI-LOOKAHEAD VERIFICATION
   For every signal generation:
   - signal at bar t uses only data from bars 0..t
   - scaler fitted on train only, never refit on test
   - Print: "Train ends: {date}, Test starts: {date}"

2. OUT-OF-SAMPLE PERFORMANCE
   Print for every symbol:
   - In-sample Sharpe vs Out-of-sample Sharpe
   - Flag if OS Sharpe < 0.3 × IS Sharpe (likely overfit)

3. METRICS SANITY CHECK
   Manually verify one trade:
   - Entry price, exit price → compute return manually
   - Compare to trade_log entry
   - Show the calculation

4. RUN ALL TESTS
   python -m pytest tests/ -v --tb=short
   All must pass.

5. REQUIREMENTS.TXT
   Freeze: pip freeze > requirements.txt
   Must include: hmmlearn, scikit-learn, pandas,
   numpy, yfinance, streamlit, plotly, joblib
```

---

## PHASE B — OpenEXI Integration Prompt

```
## HMM Integration into OpenEXI

Phase A built a standalone HMM trading system.
Phase B integrates it into OpenEXI as a third signal
source in the MasterAgent Think layer.

Read ALL of these before writing any code:
@workspace ARCHITECTURE.md
@workspace backend/app/agents/master_agent.py
@workspace backend/app/agents/market_tools.py
@workspace backend/app/models.py
@workspace backend/app/services/kernel.py
@workspace backend/app/services/state_service.py
@workspace backend/app/agents/box_trade_agent.py
@workspace backend/app/routers/agent_ops.py
@workspace frontend/src/components/MarketRegimePanel/MarketRegimePanel.tsx
@workspace backend/tests/test_master_agent.py
@workspace backend/tests/test_state_service.py

---

## SESSION RULES (Non-Negotiable)

1. READ BEFORE WRITE — read everything above first.
2. LLM ISOLATION — no new Azure OpenAI calls in HMM code.
   HMM is pure Python/numpy — no LLM anywhere.
3. MEMORY BUDGET — container is 1 GiB total.
   HMM model file must be < 5 MB (GaussianHMM is tiny).
   Do NOT import torch or transformers in HMM code.
4. FEATURE FLAG
   All HMM changes gated by: settings.hmm_enabled: bool = False
   Default OFF during implementation. Enable in final session.
5. FINANCIAL MATH — same rules as Phase A.
6. REGRESSION PROTECTION
   python -m pytest tests/ -x --tb=short after every task.
   All 1246 existing tests must pass. Show count.
7. PATTERN MATCHING — follow existing master_agent.py,
   kernel.py plugin registration, and SK tool patterns exactly.

---

## SESSION 6 — RegimeDetector Service + SK Plugin

Files to create:
  backend/app/services/regime_detector.py
  backend/app/agents/hmm_tools.py
  backend/app/models/hmm_models.py  (or add to models.py)
  backend/tests/test_regime_detector.py

### Task 6.1 — Models

Add to backend/app/models.py:

```python
class MarketRegimeHMM(str, Enum):
    STRONG_BULL  = "strong_bull"
    BULL         = "bull"
    NEUTRAL_BULL = "neutral_bull"
    NEUTRAL      = "neutral"
    NEUTRAL_BEAR = "neutral_bear"
    BEAR         = "bear"
    CRASH        = "crash"

class HMMRegimeSignal(BaseModel):
    symbol: str
    regime: MarketRegimeHMM
    confidence: float             # highest state probability
    regime_probabilities: dict[str, float]  # all 7 states
    is_bullish: bool              # regime in [strong_bull, bull, neutral_bull]
    is_bearish: bool              # regime in [bear, crash]
    strategy_recommendation: str  # "long", "flat", "short", "cash"
    model_trained_on: str         # ISO date of training cutoff
    timestamp: datetime
```

### Task 6.2 — RegimeDetector Service

File: backend/app/services/regime_detector.py
Class: RegimeDetector (singleton, follows cosmos.py pattern)

```python
class RegimeDetector:
    """
    Wraps the standalone HMM model for use inside OpenEXI.
    Loads pre-trained model from data/models/hmm/{symbol}.pkl
    Falls back to graceful degradation if model not found.
    Never raises — always returns HMMRegimeSignal.
    """

    MODEL_DIR = "data/models/hmm"

    def __init__(self):
        self._models: dict[str, RegimeHMM] = {}
        self._engineers: dict[str, FeatureEngineer] = {}
        self._lock = asyncio.Lock()

    async def get_regime(
        self, symbol: str
    ) -> HMMRegimeSignal:
        """
        1. Load model for symbol (cache in memory after first load)
        2. Fetch last 60 bars of OHLCV from DataProvider
        3. Engineer features
        4. Predict current regime
        5. Return HMMRegimeSignal
        On any failure: return HMMRegimeSignal with
          regime=NEUTRAL, confidence=0.0, is_bullish=False
        """

    async def retrain(
        self, symbol: str, period_days: int = 730
    ) -> HMMRegimeSignal:
        """
        Retrain model on latest data.
        Save updated model to MODEL_DIR.
        Return new current regime signal.
        Called via HITL approval when StrategyUpdateEngine
        proposes a retrain.
        """

    def _load_model(self, symbol: str) -> bool:
        """Load from pickle. Return False if not found."""

    def _graceful_degradation(
        self, symbol: str, error: str
    ) -> HMMRegimeSignal:
        """Return neutral signal with is_bullish=False."""
```

### Task 6.3 — HMM SK Plugin

File: backend/app/agents/hmm_tools.py
Class: HMMPlugin (follows market_tools.py pattern exactly)

```python
class HMMPlugin:

    @kernel_function(
        name="get_hmm_regime",
        description="Get the current Hidden Markov Model market "
        "regime for a symbol. Returns regime label, confidence, "
        "and strategy recommendation (long/flat/short/cash)."
    )
    async def get_hmm_regime(
        self, symbol: str = "BTC-USD"
    ) -> str:
        """Returns JSON string of HMMRegimeSignal."""
        ...

    @kernel_function(
        name="get_regime_history",
        description="Get regime label history for last N bars. "
        "Useful for detecting regime transitions."
    )
    async def get_regime_history(
        self,
        symbol: str = "BTC-USD",
        bars: int = 24,
    ) -> str:
        """Returns JSON list of {timestamp, regime, confidence}."""
        ...

    @kernel_function(
        name="retrain_hmm",
        description="Retrain the HMM model for a symbol on "
        "latest market data. Admin-only action."
    )
    async def retrain_hmm(
        self, symbol: str = "BTC-USD"
    ) -> str:
        """Triggers retrain. Returns new regime signal."""
        ...
```

Register in kernel.py:
```python
if settings.hmm_enabled:
    kernel.add_plugin(HMMPlugin(), plugin_name="hmm")
```

Tests (test_regime_detector.py):
- get_regime returns HMMRegimeSignal with all fields
- get_regime returns neutral signal when model not found
- get_regime returns neutral signal on data fetch failure
- is_bullish True only for strong_bull, bull, neutral_bull
- is_bearish True only for bear, crash
- retrain saves model to correct path
- _load_model returns False for unknown symbol
- All DataProvider and model calls mocked

---

## SESSION 7 — MasterAgent HMM Ensemble

File: backend/app/agents/master_agent.py
Modify synthesize_strategy() — do NOT remove existing logic.
Tests: add to backend/tests/test_master_agent.py

Current ensemble (2 signals):
  LSTM direction × TimesFM direction → agreement score

New ensemble (3 signals):
  LSTM direction × TimesFM direction × HMM regime → agreement score

Changes inside hmm_enabled feature flag:

```python
async def synthesize_strategy(
    self, symbol: str, ...
) -> StrategyEvent | None:

    # Existing LSTM + TimesFM logic unchanged
    lstm_direction = ...
    timesfm_direction = ...
    agreement = (lstm_direction == timesfm_direction)

    # ── NEW: HMM regime gate ──────────────────────────
    if settings.hmm_enabled:
        hmm_signal = await regime_detector.get_regime(symbol)

        # HMM veto: if regime is crash or bear,
        # block any long signal regardless of LSTM/TimesFM
        if hmm_signal.regime in [
            MarketRegimeHMM.CRASH,
            MarketRegimeHMM.BEAR
        ] and lstm_direction == "up":
            logger.info(
                "HMM veto: %s regime blocks long signal "
                "for %s", hmm_signal.regime, symbol
            )
            return None

        # HMM boost: if all three agree, increase confidence
        if (agreement
                and hmm_signal.is_bullish
                and lstm_direction == "up"):
            confidence *= 1.15  # 15% boost capped at 1.0
            confidence = min(1.0, confidence)

        # Add HMM context to marketContext string
        market_context += (
            f"\nHMM Regime: {hmm_signal.regime} "
            f"({hmm_signal.confidence:.1%} confidence)"
        )

    # ── EXISTING: confidence threshold check (unchanged) ──
    if confidence < 0.55:
        return None
    ...
```

Update StrategyEvent model (add fields):
```python
hmm_regime: str | None = None
hmm_confidence: float | None = None
hmm_strategy_recommendation: str | None = None
```

Tests to add to test_master_agent.py:
- HMM veto blocks long signal in bear/crash regime
- HMM boost raises confidence when all three agree (≤ 1.0)
- hmm_enabled=False → existing behavior exactly unchanged
- HMM failure → graceful degradation, does not block trade
- StrategyEvent has hmm_regime field populated
- All 3-signal agreement → confidence boosted
- LSTM up + TimesFM up + HMM bear → None returned (vetoed)
- LSTM down + HMM crash → None (LSTM already agreed)

---

## SESSION 8 — HMM-Gated Box Trade + HMMStrategy

### Task 8.1 — HMM Gate for Box Trade

File: backend/app/agents/box_trade_agent.py
Add regime gate to analyze() — do NOT remove existing logic.
Tests: add to backend/tests/test_box_trade.py

```python
async def analyze(
    self, symbol: str, config: BoxTradeConfig
) -> BoxTradeSession:

    # ── NEW: HMM regime gate ──────────────────────────
    if settings.hmm_enabled:
        hmm_signal = await regime_detector.get_regime(symbol)
        if hmm_signal.regime in [
            MarketRegimeHMM.CRASH,
            MarketRegimeHMM.BEAR,
            MarketRegimeHMM.NEUTRAL_BEAR,
        ]:
            logger.info(
                "BoxTrade blocked by HMM regime %s for %s",
                hmm_signal.regime, symbol
            )
            session.skip_reason = (
                f"HMM regime gate: {hmm_signal.regime} — "
                f"box trade paused in bearish conditions"
            )
            return session

        # Adjust box width by regime
        if hmm_signal.regime == MarketRegimeHMM.STRONG_BULL:
            config.target_bps = int(config.target_bps * 1.2)
        elif hmm_signal.regime == MarketRegimeHMM.NEUTRAL_BULL:
            config.target_bps = int(config.target_bps * 0.8)

    # ── EXISTING: box range construction (unchanged) ──
    ...
```

Tests to add:
- analyze returns early when regime is crash/bear/neutral_bear
- session.skip_reason set with regime name
- target_bps boosted 20% in strong_bull regime
- target_bps reduced 20% in neutral_bull regime
- hmm_enabled=False → exact existing behavior

### Task 8.2 — New HMM Strategy Endpoint

File: backend/app/routers/agent_ops.py
Add new endpoint:

```
POST /api/agent/hmm/regime
  Body: { "symbol": "BTC-USD" }
  Returns: HMMRegimeSignal

POST /api/agent/hmm/retrain
  Body: { "symbol": "BTC-USD" }
  Auth: Admin only
  Returns: HMMRegimeSignal (new regime after retrain)

GET /api/agent/hmm/history
  Params: symbol, bars (default 24)
  Returns: list[{timestamp, regime, confidence}]
```

Tests: add to test_agent_ops_routes.py:
- POST /api/agent/hmm/regime returns HMMRegimeSignal
- POST /api/agent/hmm/regime 422 for unknown symbol
- POST /api/agent/hmm/retrain requires admin → 401 for user
- GET /api/agent/hmm/history returns list of correct length

---

## SESSION 9 — Frontend Regime Overlay

File: frontend/src/components/MarketRegimePanel/MarketRegimePanel.tsx
Add HMM regime display below existing regime panel.
Tests: add to MarketRegimePanel.test.tsx

```tsx
// HMM Regime section (below existing regime content)
{settings.hmmEnabled && hmmSignal && (
  <div className="mt-3 pt-3 border-t">
    <div className="flex justify-between items-center mb-2">
      <span className="text-sm font-medium text-gray-600">
        HMM Regime
      </span>
      <HMMRegimeBadge regime={hmmSignal.regime} />
    </div>

    {/* Confidence bar */}
    <div className="space-y-1">
      {Object.entries(hmmSignal.regime_probabilities)
        .sort(([,a],[,b]) => b - a)
        .map(([regime, prob]) => (
          <div key={regime} className="flex items-center gap-2">
            <span className="text-xs w-24 text-gray-500">
              {regime.replace("_", " ")}
            </span>
            <div className="flex-1 bg-gray-100 rounded-full h-1.5">
              <div
                className={`h-1.5 rounded-full ${regimeColor(regime)}`}
                style={{ width: `${prob * 100}%` }}
              />
            </div>
            <span className="text-xs text-gray-500 w-8">
              {(prob * 100).toFixed(0)}%
            </span>
          </div>
        ))}
    </div>

    {/* HMM veto warning */}
    {hmmSignal.is_bearish && (
      <div className="mt-2 px-3 py-2 bg-red-50 rounded-lg
                      text-xs text-red-700 flex items-center gap-1">
        ⛔ HMM regime gate active — box trade paused
      </div>
    )}
  </div>
)}
```

Regime color map:
```typescript
const regimeColor = (regime: string): string => ({
  strong_bull:  "bg-emerald-600",
  bull:         "bg-green-500",
  neutral_bull: "bg-lime-400",
  neutral:      "bg-gray-400",
  neutral_bear: "bg-yellow-400",
  bear:         "bg-orange-500",
  crash:        "bg-red-600",
}[regime] ?? "bg-gray-300")
```

Add to agentApi.ts:
```typescript
interface HMMRegimeSignal {
  symbol: string
  regime: string
  confidence: number
  regime_probabilities: Record<string, number>
  is_bullish: boolean
  is_bearish: boolean
  strategy_recommendation: string
  model_trained_on: string
  timestamp: string
}

export const getHMMRegime = (symbol: string) =>
  api.post<HMMRegimeSignal>("/api/agent/hmm/regime", { symbol })
```

ARCHITECTURE.md updates (final task of Session 9):
- Section 2: add hmm_tools.py, regime_detector.py,
  hmm_models paths
- Section 4: add hmmlearn to tech stack table
- Section 5.2: add HMMRegimeSignal, MarketRegimeHMM models
- Section 6: add 3 new HMM endpoints
- Section 7.1: add hmm plugin with 3 tools
- Section 12: update Phase 4 status to include HMM

---

## END-OF-PHASE B CHECKLIST

1. MEMORY BUDGET
   Run: docker stats (after container start)
   RSS must stay under 900 MB.
   HMM models: ls -lh data/models/hmm/
   Each .pkl must be < 5 MB.

2. FEATURE FLAG VERIFY
   grep -rn "hmm_enabled" backend/app/
   Every HMM code path must be inside the flag check.
   settings.hmm_enabled=False must produce zero
   behavior change in all existing tests.

3. REGRESSION — full suite
   python -m pytest tests/ -v --tb=short
   Must show >= 1246 tests, all passing.

4. LLM ISOLATION CHECK
   grep -rn "azure_openai\|kernel.invoke" \
     backend/app/services/regime_detector.py \
     backend/app/agents/hmm_tools.py
   Result must be empty.

5. ENABLE FLAG
   Set settings.hmm_enabled = True as default.
   Run full test suite again. All must pass.
```

---

## Dependency Reference

### Standalone (requirements.txt)
```
hmmlearn>=0.3.0
scikit-learn>=1.4.0
pandas>=2.0.0
numpy>=1.26.0
yfinance>=0.2.36
streamlit>=1.32.0
plotly>=5.19.0
joblib>=1.3.0
pytest>=8.0.0
```

### OpenEXI Addition (backend/requirements.txt)
```
hmmlearn>=0.3.0   # add this line — tiny, no GPU needed
```

### Memory Budget Check (Phase B)
| Component | Memory |
|-----------|--------|
| Python + FastAPI | ~80 MB |
| LSTM model | ~120 MB |
| TimesFM | ~400 MB |
| HMM (all 5 symbols) | ~25 MB |
| **Total** | **~625 MB** ✅ under 1 GiB |