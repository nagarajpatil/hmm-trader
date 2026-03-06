"""Feature engineering for HMM regime detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class FeatureEngineer:
    """
    Computes 9 HMM features plus auxiliary columns needed by the
    strategy confirmation engine.  All features use only data ≤ t
    (no look-ahead bias).
    """

    # The 9 features fed into the HMM (scaled by StandardScaler)
    FEATURE_COLUMNS = [
        "log_return",
        "range_norm",
        "volume_change",
        "volatility_5",
        "volatility_20",
        "momentum_5",
        "momentum_20",
        "rsi_14",
        "volume_ma_ratio",
    ]

    def __init__(self) -> None:
        self._scaler: StandardScaler | None = None
        self._scaler_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all features from an OHLCV DataFrame.

        Returns a new DataFrame with the original columns plus all
        feature columns.  Rows containing NaN (initial window rows)
        are dropped.
        """
        result = df.copy()
        close = result["close"]
        high = result["high"]
        low = result["low"]
        volume = result["volume"].replace(0, np.nan)  # guard log(0)

        # 1. log_return
        result["log_return"] = np.log(close / close.shift(1))

        # 2. range_norm  (high-low spread, normalised by close)
        result["range_norm"] = (high - low) / close

        # 3. volume_change
        result["volume_change"] = np.log(volume / volume.shift(1))

        # 4-5. Rolling volatility (std of log_return)
        result["volatility_5"]  = result["log_return"].rolling(5).std()
        result["volatility_20"] = result["log_return"].rolling(20).std()

        # 6-7. Momentum
        result["momentum_5"]  = close / close.shift(5) - 1
        result["momentum_20"] = close / close.shift(20) - 1

        # 8. RSI (scaled 0–1)
        result["rsi_14"] = self._compute_rsi(close, 14) / 100.0

        # 9. Volume relative to its 20-period MA
        result["volume_ma_ratio"] = volume / volume.rolling(20).mean()

        # Auxiliary columns (used by strategy, not scaled by HMM)
        result["close_ma_20"]       = close.rolling(20).mean()
        result["range_norm_median"] = result["range_norm"].rolling(20).median()

        # Drop initial NaN rows created by rolling windows
        result = result.dropna()
        return result

    def fit_scaler(self, train_df: pd.DataFrame) -> None:
        """Fit StandardScaler on TRAINING data only.  Must be called once."""
        feature_data = train_df[self.FEATURE_COLUMNS].values
        self._scaler = StandardScaler()
        self._scaler.fit(feature_data)
        self._scaler_fitted = True

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Apply the fitted scaler to produce the feature matrix for HMM.

        Raises RuntimeError if fit_scaler() has not been called.
        """
        if not self._scaler_fitted or self._scaler is None:
            raise RuntimeError(
                "fit_scaler() must be called before transform()"
            )
        return self._scaler.transform(df[self.FEATURE_COLUMNS].values)

    def train_test_split(
        self,
        df: pd.DataFrame,
        train_pct: float = 0.70,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Time-based split (never random).
        train = first 70 %, test = last 30 %.
        """
        split_idx = int(len(df) * train_pct)
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """Wilder-style RSI using exponential weighted moving average."""
        delta = close.diff()
        gain  = delta.clip(lower=0)
        loss  = -delta.clip(upper=0)

        # EWM with com = period-1 approximates Wilder's smoothing (alpha=1/period)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        # Fill cases where avg_loss == 0 (no losses → RSI = 100)
        rsi = rsi.fillna(100)
        return rsi
