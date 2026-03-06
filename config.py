"""Global configuration — all paths and constants live here."""
from __future__ import annotations
import os

try:
    from dotenv import load_dotenv
    load_dotenv(override=False)  # load .env; existing env vars take precedence
except ImportError:
    pass  # python-dotenv not installed — rely on already-set env vars

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
DATA_DIR   = os.path.join(BASE_DIR, "data")

os.makedirs(MODELS_DIR, exist_ok=True)

# ── Alpaca Markets (crypto — BTC-USD) ─────────────────────────────────
ALPACA_DATA_URL   = "https://data.alpaca.markets/v1beta3/crypto/us"
ALPACA_STREAM_URL = "wss://stream.data.alpaca.markets/v1beta3/crypto/us"
ALPACA_API_KEY    = os.environ.get("ALPACA_API_KEY", "")
ALPACA_API_SECRET = os.environ.get("ALPACA_API_SECRET", "")

ASSETS = {
    "BTC-USD": {
        "type":             "crypto",
        "interval":         "1h",
        "alpaca_symbol":    "BTC/USD",
        "alpaca_timeframe": "1Hour",
        "source":           "alpaca",
    },
}

REGIME_COLORS = {
    "strong_bull":  "#006400",  # darkgreen
    "bull":         "#008000",  # green
    "neutral_bull": "#2E8B57",  # seagreen  (replaces lightgreen — better contrast)
    "neutral":      "#4A4A4A",  # dark charcoal  (replaces gray)
    "neutral_bear": "#B8860B",  # dark goldenrod (replaces lightyellow — readable)
    "bear":         "#CC5500",  # burnt orange (replaces orange)
    "crash":        "#CC0000",  # dark red
}

REGIME_LABELS = [
    "strong_bull", "bull", "neutral_bull",
    "neutral", "neutral_bear", "bear", "crash",
]
