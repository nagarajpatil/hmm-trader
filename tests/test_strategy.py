"""Tests for strategy/confirmations.py and strategy/regime_strategy.py."""
from __future__ import annotations

import pandas as pd
import pytest

from strategy.confirmations import ConfirmationEngine
from strategy.regime_strategy import RegimeStrategy


# ── Helpers ───────────────────────────────────────────────────────────

def _bullish_row() -> pd.Series:
    """Row where all 8 confirmation factors are True."""
    return pd.Series({
        "rsi_14":           0.50,   # < 0.90 ✓
        "momentum_5":       0.02,   # > 0 ✓
        "momentum_20":      0.03,   # > momentum_5 ✓  (macd_positive)
        "volatility_5":     0.01,   # < 2 × volatility_20 ✓
        "volatility_20":    0.01,
        "volume_ma_ratio":  1.50,   # > 1.0 ✓
        "range_norm":       0.05,   # > range_norm_median ✓
        "range_norm_median":0.02,
        "close":            110.0,  # > close_ma_20 ✓
        "close_ma_20":      100.0,
    })


def _bearish_row() -> pd.Series:
    """Row that fails most confirmation factors."""
    return pd.Series({
        "rsi_14":           0.95,   # overbought — fails
        "momentum_5":      -0.05,   # negative — fails
        "momentum_20":     -0.03,   # < momentum_5 — fails macd_positive
        "volatility_5":     0.06,   # > 2× volatility_20 — fails
        "volatility_20":    0.02,
        "volume_ma_ratio":  0.50,   # below average — fails
        "range_norm":       0.01,   # below median — fails
        "range_norm_median":0.03,
        "close":            90.0,   # below MA — fails
        "close_ma_20":     100.0,
    })


@pytest.fixture
def ce() -> ConfirmationEngine:
    return ConfirmationEngine()


@pytest.fixture
def strategy(ce) -> RegimeStrategy:
    return RegimeStrategy(ce, allow_short=False)


# ── ConfirmationEngine tests ──────────────────────────────────────────

class TestConfirmationEngine:
    def test_all_factors_pass_on_bullish_row(self, ce):
        confirmed, passed, failed = ce.check_all(
            _bullish_row(), regime="bull", required=7
        )
        assert len(passed) == 8
        assert len(failed) == 0
        assert confirmed is True

    def test_fails_when_below_required_threshold(self, ce):
        confirmed, passed, failed = ce.check_all(
            _bearish_row(), regime="neutral_bear", required=7
        )
        assert confirmed is False

    def test_passed_plus_failed_always_equals_8(self, ce):
        _, passed, failed = ce.check_all(_bullish_row(), regime="bull")
        assert len(passed) + len(failed) == 8

    def test_regime_extreme_fear_fails_when_crash(self, ce):
        row = _bullish_row()
        assert not ce._regime_not_extreme_fear(row, "crash")
        assert not ce._regime_not_extreme_fear(row, "bear")
        assert ce._regime_not_extreme_fear(row, "bull")

    def test_rsi_overbought_fails_above_90_pct(self, ce):
        row            = _bullish_row().copy()
        row["rsi_14"]  = 0.95
        assert not ce._rsi_not_overbought(row)

    def test_rsi_passes_below_90_pct(self, ce):
        row            = _bullish_row().copy()
        row["rsi_14"]  = 0.89
        assert ce._rsi_not_overbought(row)

    def test_volatility_acceptable_fails_on_spike(self, ce):
        row                  = _bullish_row().copy()
        row["volatility_5"]  = 0.10   # 5× vol_20 — fails
        row["volatility_20"] = 0.01
        assert not ce._volatility_acceptable(row)

    def test_volume_confirming_fails_below_1(self, ce):
        row                    = _bullish_row().copy()
        row["volume_ma_ratio"] = 0.80
        assert not ce._volume_confirming(row)

    def test_adx_fails_when_range_below_median(self, ce):
        row                      = _bullish_row().copy()
        row["range_norm"]        = 0.01
        row["range_norm_median"] = 0.05
        assert not ce._adx_trending(row)

    def test_macd_fails_when_short_momentum_exceeds_long(self, ce):
        row                = _bullish_row().copy()
        row["momentum_20"] = 0.01
        row["momentum_5"]  = 0.03   # short > long → MACD negative
        assert not ce._macd_positive(row)

    def test_price_above_ma_fails_below_ma(self, ce):
        row               = _bullish_row().copy()
        row["close"]      = 90.0
        row["close_ma_20"]= 100.0
        assert not ce._price_above_ma(row)


# ── RegimeStrategy.signal() tests ─────────────────────────────────────

class TestRegimeStrategySignal:
    def test_bullish_regime_with_confirmations_returns_long(self, strategy):
        target, reason = strategy.signal(_bullish_row(), "bull", current_position=0)
        assert target == 1
        assert "LONG" in reason

    def test_neutral_regime_returns_flat(self, strategy):
        target, _ = strategy.signal(_bullish_row(), "neutral", current_position=0)
        assert target == 0

    def test_crash_regime_returns_flat(self, strategy):
        target, _ = strategy.signal(_bullish_row(), "crash", current_position=0)
        assert target == 0

    def test_bear_regime_flat_when_short_disabled(self, strategy):
        # allow_short=False by default
        target, _ = strategy.signal(_bullish_row(), "bear", current_position=0)
        assert target == 0

    def test_bear_regime_short_when_short_enabled(self, ce):
        strat  = RegimeStrategy(ce, allow_short=True)
        target, _ = strat.signal(_bullish_row(), "bear", current_position=0)
        assert target == -1

    def test_confirmation_failure_returns_flat(self, strategy):
        # bearish row will fail confirmations in bull regime
        target, reason = strategy.signal(_bearish_row(), "bull", current_position=0)
        assert target == 0
        assert "Confirmation failed" in reason

    def test_neutral_bull_requires_only_6_confirmations(self, ce):
        """
        Manually craft a row passing exactly 6 factors.
        Strategy should allow entry in neutral_bull.
        """
        strat = RegimeStrategy(ce)
        # Start with all 8 passing
        row                  = _bullish_row().copy()
        # Fail: volume_confirming and adx_trending (2 failures → 6 passes)
        row["volume_ma_ratio"]   = 0.5
        row["range_norm"]        = 0.001
        row["range_norm_median"] = 0.05

        target, _ = strat.signal(row, "neutral_bull", current_position=0)
        assert target == 1


# ── RegimeStrategy.should_exit() tests ───────────────────────────────

class TestShouldExit:
    def test_no_exit_when_flat(self, strategy):
        should, _ = strategy.should_exit(0, "neutral_bear", "bull")
        assert should is False

    def test_exit_on_neutral_bear(self, strategy):
        should, reason = strategy.should_exit(1, "neutral_bear", "bull")
        assert should is True
        assert "neutral_bear" in reason

    def test_exit_on_bear(self, strategy):
        should, _ = strategy.should_exit(1, "bear", "bull")
        assert should is True

    def test_exit_on_crash(self, strategy):
        should, _ = strategy.should_exit(1, "crash", "strong_bull")
        assert should is True

    def test_no_exit_in_bullish_regime(self, strategy):
        for regime in ("strong_bull", "bull", "neutral_bull", "neutral"):
            should, _ = strategy.should_exit(1, regime, "bull")
            assert should is False, f"Unexpected exit in regime={regime}"
