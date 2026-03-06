"""8-factor trade confirmation engine."""
from __future__ import annotations

import pandas as pd


class ConfirmationEngine:
    """
    8-factor confirmation system.
    A trade is only taken when N of 8 factors confirm.
    Default: 7 of 8 required for entry.
    """

    FACTOR_NAMES = [
        "rsi_not_overbought",
        "momentum_positive",
        "volatility_acceptable",
        "volume_confirming",
        "adx_trending",
        "macd_positive",
        "price_above_ma",
        "regime_not_extreme_fear",
    ]

    def check_all(
        self,
        row: pd.Series,
        regime: str,
        required: int = 7,
    ) -> tuple[bool, list[str], list[str]]:
        """
        Evaluate all 8 factors against the current bar (row).

        Returns:
            (confirmed, passed_factor_names, failed_factor_names)
        """
        results = {
            "rsi_not_overbought":      self._rsi_not_overbought(row),
            "momentum_positive":       self._momentum_positive(row),
            "volatility_acceptable":   self._volatility_acceptable(row),
            "volume_confirming":       self._volume_confirming(row),
            "adx_trending":            self._adx_trending(row),
            "macd_positive":           self._macd_positive(row),
            "price_above_ma":          self._price_above_ma(row),
            "regime_not_extreme_fear": self._regime_not_extreme_fear(row, regime),
        }

        passed = [name for name, ok in results.items() if ok]
        failed = [name for name, ok in results.items() if not ok]
        return len(passed) >= required, passed, failed

    # ------------------------------------------------------------------
    # The 8 individual factors
    # ------------------------------------------------------------------

    def _rsi_not_overbought(self, row: pd.Series) -> bool:
        """RSI < 90 — using rsi_14 feature already scaled 0-1, so < 0.90."""
        return float(row.get("rsi_14", 0.5)) < 0.90

    def _momentum_positive(self, row: pd.Series) -> bool:
        """5-bar momentum > 0 (price trending up recently)."""
        return float(row.get("momentum_5", 0.0)) > 0.0

    def _volatility_acceptable(self, row: pd.Series) -> bool:
        """
        Current vol not more than 2× baseline vol:
        volatility_5 < 2 × volatility_20
        """
        vol5  = float(row.get("volatility_5",  0.0))
        vol20 = float(row.get("volatility_20", 1.0))
        if vol20 <= 0:
            return True  # undefined baseline → no filter
        return vol5 < 2.0 * vol20

    def _volume_confirming(self, row: pd.Series) -> bool:
        """Volume above its 20-period mean (volume_ma_ratio > 1.0)."""
        return float(row.get("volume_ma_ratio", 0.0)) > 1.0

    def _adx_trending(self, row: pd.Series) -> bool:
        """
        Surrogate ADX: range_norm must exceed its rolling 20-period
        median (pre-computed in features as range_norm_median).
        """
        rn        = float(row.get("range_norm", 0.0))
        rn_median = float(row.get("range_norm_median", rn * 0.8))
        return rn > rn_median

    def _macd_positive(self, row: pd.Series) -> bool:
        """
        MACD-like: long momentum stronger than short momentum.
        momentum_20 > momentum_5 implies sustained uptrend.
        """
        return float(row.get("momentum_20", 0.0)) > float(row.get("momentum_5", 0.0))

    def _price_above_ma(self, row: pd.Series) -> bool:
        """Price above its 20-period moving average (close_ma_20)."""
        close     = float(row.get("close", 0.0))
        ma_20     = float(row.get("close_ma_20", close))
        return close > ma_20

    def _regime_not_extreme_fear(self, row: pd.Series, regime: str) -> bool:
        """Do not enter if in crash or bear regime."""
        return regime not in {"crash", "bear"}
