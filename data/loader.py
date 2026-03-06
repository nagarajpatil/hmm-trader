"""Market data loader — Alpaca REST (historical) + WebSocket (live stream)."""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

import pandas as pd
import requests

from config import ALPACA_DATA_URL


class DataLoadError(Exception):
    """Raised when data fetching or validation fails."""


class MarketDataLoader:
    SUPPORTED_ASSETS = {
        "BTC-USD": {
            "type":             "crypto",
            "interval":         "1h",
            "alpaca_symbol":    "BTC/USD",
            "alpaca_timeframe": "1Hour",
            "source":           "alpaca",
        },
    }

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
    ) -> None:
        # Use provided value when not None; fall back to env var otherwise.
        # An explicitly-passed empty string stays empty (important for tests).
        self._api_key    = api_key    if api_key    is not None else os.environ.get("ALPACA_API_KEY", "")
        self._api_secret = api_secret if api_secret is not None else os.environ.get("ALPACA_API_SECRET", "")

    def fetch(
        self,
        symbol: str,
        period_days: int = 730,
        interval: str | None = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV for a symbol.

        BTC-USD  → Alpaca Markets crypto bars (hourly).
        IBIT / GBTC / SPY / QQQ → AlphaVantage daily bars.

        Returns DataFrame with columns [open, high, low, close, volume, symbol],
        DatetimeIndex UTC-aware, sorted ascending.
        Raises DataLoadError with a clear message on any failure.
        """
        if symbol not in self.SUPPORTED_ASSETS:
            raise DataLoadError(
                f"Unknown symbol '{symbol}'. "
                f"Supported: {list(self.SUPPORTED_ASSETS.keys())}"
            )

        asset_info = self.SUPPORTED_ASSETS[symbol]
        source     = asset_info["source"]

        if source == "alpaca":
            return self._fetch_alpaca(symbol, asset_info, period_days)
        else:
            raise DataLoadError(f"Unknown data source '{source}' for {symbol}")

    # ------------------------------------------------------------------
    # Alpaca (crypto hourly)
    # ------------------------------------------------------------------

    def _fetch_alpaca(
        self,
        symbol: str,
        asset_info: dict,
        period_days: int,
    ) -> pd.DataFrame:
        if not self._api_key or not self._api_secret:
            raise DataLoadError(
                "Alpaca credentials not found. Set ALPACA_API_KEY and "
                "ALPACA_API_SECRET environment variables."
            )

        alpaca_sym = asset_info["alpaca_symbol"]
        timeframe  = asset_info["alpaca_timeframe"]

        time_end   = datetime.now(tz=timezone.utc)
        time_start = time_end - timedelta(days=period_days)

        url     = f"{ALPACA_DATA_URL}/bars"
        headers = {
            "APCA-API-KEY-ID":     self._api_key,
            "APCA-API-SECRET-KEY": self._api_secret,
        }

        all_bars: list[dict] = []
        next_page_token: str | None = None

        while True:
            params: dict = {
                "symbols":   alpaca_sym,
                "timeframe": timeframe,
                "start":     time_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end":       time_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "limit":     10_000,
                "sort":      "asc",
            }
            if next_page_token:
                params["page_token"] = next_page_token

            try:
                resp = requests.get(url, params=params, headers=headers, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except requests.RequestException as exc:
                raise DataLoadError(
                    f"Alpaca request failed for {symbol}: {exc}"
                ) from exc
            except Exception as exc:
                raise DataLoadError(
                    f"Failed to parse Alpaca response for {symbol}: {exc}"
                ) from exc

            bars = data.get("bars", {}).get(alpaca_sym, [])
            if bars:
                all_bars.extend(bars)

            next_page_token = data.get("next_page_token")
            if not next_page_token:
                break

        if not all_bars:
            raise DataLoadError(f"No data returned from Alpaca for {symbol}")

        try:
            df = pd.DataFrame(all_bars)
            df.index = pd.to_datetime(df["t"], format="ISO8601", utc=True)
            df = df.rename(columns={
                "o": "open",
                "h": "high",
                "l": "low",
                "c": "close",
                "v": "volume",
            })
        except Exception as exc:
            raise DataLoadError(
                f"Failed to parse Alpaca response for {symbol}: {exc}"
            ) from exc

        return self._validate_and_clean(df, symbol)

    # ------------------------------------------------------------------
    # Common validation
    # ------------------------------------------------------------------

    def _validate_and_clean(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        required_cols = ["open", "high", "low", "close", "volume"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise DataLoadError(
                f"Missing columns in response for {symbol}: {missing}"
            )

        df = df[required_cols].copy()
        df["symbol"] = symbol
        df = df.dropna(subset=required_cols)
        df = df.sort_index()

        if len(df) < 500:
            raise DataLoadError(
                f"Insufficient data for {symbol}: "
                f"got {len(df)} rows, need >= 500"
            )

        return df


    def fetch_multi(
        self,
        symbols: list[str],
        period_days: int = 730,
    ) -> dict[str, pd.DataFrame]:
        """Fetch multiple symbols. Returns dict[symbol → DataFrame]."""
        return {sym: self.fetch(sym, period_days=period_days) for sym in symbols}


# ══════════════════════════════════════════════════════════════════════
# Real-time WebSocket stream
# ══════════════════════════════════════════════════════════════════════

class CryptoStreamClient:
    """
    Real-time BTC/USD 1-minute bar feed via Alpaca WebSocket.

    Connects to wss://stream.data.alpaca.markets/v1beta3/crypto/us using
    alpaca-py's CryptoDataStream and runs the connection in a daemon thread
    so it never blocks the calling code.

    Usage::

        client = CryptoStreamClient(api_key, api_secret)
        client.start()
        ...
        df = client.get_bars()   # DataFrame of received bars (UTC index)
        client.stop()
    """

    SYMBOL = "BTC/USD"

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        maxbars: int = 500,
    ) -> None:
        self._api_key    = api_key
        self._api_secret = api_secret
        self._maxbars    = maxbars
        self._bars: deque[dict] = deque(maxlen=maxbars)
        self._lock   = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stream = None

    # ------------------------------------------------------------------
    def start(self) -> None:
        """Start the background streaming thread (no-op if already running)."""
        if self.is_running:
            return
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="alpaca-crypto-stream"
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the stream to close and release the thread reference."""
        stream = self._stream
        self._stream = None
        self._thread = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    def get_bars(self) -> pd.DataFrame:
        """
        Return a DataFrame of all bars received this session
        (oldest → newest, UTC DatetimeIndex).
        Columns: open, high, low, close, volume.
        """
        with self._lock:
            if not self._bars:
                return pd.DataFrame(
                    columns=["open", "high", "low", "close", "volume"]
                )
            df = pd.DataFrame(list(self._bars))
        df["time"] = pd.to_datetime(df["time"], utc=True)
        return df.set_index("time").sort_index()

    def latest_price(self) -> float | None:
        """Most recent close price, or None if no bars have arrived yet."""
        with self._lock:
            return self._bars[-1]["close"] if self._bars else None

    def bar_count(self) -> int:
        with self._lock:
            return len(self._bars)

    # ------------------------------------------------------------------
    def _run(self) -> None:
        """Entry point for the daemon thread. Reconnects with exponential backoff."""
        from alpaca.data.live import CryptoDataStream

        delay = 1  # seconds between reconnect attempts
        max_delay = 60

        while True:
            try:
                self._stream = CryptoDataStream(self._api_key, self._api_secret)

                async def _on_bar(bar) -> None:
                    with self._lock:
                        self._bars.append({
                            "time":   bar.timestamp,
                            "open":   float(bar.open),
                            "high":   float(bar.high),
                            "low":    float(bar.low),
                            "close":  float(bar.close),
                            "volume": float(bar.volume),
                        })

                self._stream.subscribe_bars(_on_bar, self.SYMBOL)
                delay = 1  # reset backoff on successful connect
                self._stream.run()  # blocks until stop() called or connection drops

            except Exception as exc:
                logger.warning("CryptoStreamClient disconnected: %s", exc)

            # If stop() was called, _stream is set to None — exit cleanly
            if self._stream is None:
                break

            logger.info("CryptoStreamClient reconnecting in %ss…", delay)
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
