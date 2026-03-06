"""Tests for risk/risk_manager.py."""
from __future__ import annotations

import pytest

from risk.risk_manager import RiskConfig, RiskManager


# ── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def default_config() -> RiskConfig:
    return RiskConfig()


@pytest.fixture
def rm(default_config) -> RiskManager:
    return RiskManager(default_config)


# ── position_size() tests ─────────────────────────────────────────────

class TestPositionSize:
    def test_strong_bull_at_full_scale(self, rm):
        size = rm.position_size(capital=10_000, price=100, leverage=1.0, regime="strong_bull")
        expected = 10_000 * 0.95 * 1.0 * 1.0   # 95 % of capital, 100 % scale
        assert abs(size - expected) < 1e-6

    def test_bull_at_80_pct_scale(self, rm):
        size = rm.position_size(capital=10_000, price=100, leverage=1.0, regime="bull")
        expected = 10_000 * 0.95 * 0.80
        assert abs(size - expected) < 1e-6

    def test_neutral_bull_at_50_pct_scale(self, rm):
        size = rm.position_size(capital=10_000, price=100, leverage=1.0, regime="neutral_bull")
        expected = 10_000 * 0.95 * 0.50
        assert abs(size - expected) < 1e-6

    def test_neutral_regime_returns_zero(self, rm):
        size = rm.position_size(capital=10_000, price=100, leverage=1.0, regime="neutral")
        assert size == 0.0

    def test_crash_regime_returns_zero(self, rm):
        size = rm.position_size(capital=10_000, price=100, leverage=1.0, regime="crash")
        assert size == 0.0

    def test_leverage_capped_at_max_leverage(self, rm):
        # Request leverage=10 but max_leverage=2.5
        size_capped   = rm.position_size(10_000, 100, leverage=10.0, regime="strong_bull")
        size_at_max   = rm.position_size(10_000, 100, leverage=2.5,  regime="strong_bull")
        assert abs(size_capped - size_at_max) < 1e-6

    def test_zero_capital_returns_zero(self, rm):
        assert rm.position_size(0, 100, 1.0, "strong_bull") == 0.0

    def test_zero_price_returns_zero(self, rm):
        assert rm.position_size(10_000, 0, 1.0, "strong_bull") == 0.0


# ── should_halt() tests ───────────────────────────────────────────────

class TestShouldHalt:
    def test_halts_when_daily_loss_exceeds_limit(self, rm):
        halt, reason = rm.should_halt(daily_pnl_pct=-0.06, current_drawdown_pct=0.05)
        assert halt is True
        assert "Daily loss" in reason

    def test_no_halt_just_below_daily_loss_limit(self, rm):
        halt, _ = rm.should_halt(daily_pnl_pct=-0.04, current_drawdown_pct=0.05)
        assert halt is False

    def test_halts_when_drawdown_exceeds_limit(self, rm):
        halt, reason = rm.should_halt(daily_pnl_pct=0.01, current_drawdown_pct=0.20)
        assert halt is True
        assert "Drawdown" in reason

    def test_no_halt_just_below_drawdown_limit(self, rm):
        halt, _ = rm.should_halt(daily_pnl_pct=0.01, current_drawdown_pct=0.14)
        assert halt is False

    def test_no_halt_when_all_normal(self, rm):
        halt, _ = rm.should_halt(daily_pnl_pct=0.02, current_drawdown_pct=0.05)
        assert halt is False


# ── apply_stop_loss() tests ───────────────────────────────────────────

class TestApplyStopLoss:
    def test_long_stop_triggers_at_correct_price(self):
        cfg = RiskConfig(stop_loss_pct=0.03)
        rm  = RiskManager(cfg)
        # Entry 100, 3 % stop → stop at 97
        triggered, reason = rm.apply_stop_loss(
            entry_price=100, current_price=96.9,
            position=1, highest_price=100
        )
        assert triggered is True
        assert "97" in reason or "stop-loss" in reason.lower()

    def test_long_stop_does_not_trigger_above_stop(self):
        cfg = RiskConfig(stop_loss_pct=0.03)
        rm  = RiskManager(cfg)
        triggered, _ = rm.apply_stop_loss(
            entry_price=100, current_price=98.0,
            position=1, highest_price=100
        )
        assert triggered is False

    def test_trailing_stop_triggers_after_pullback(self):
        cfg = RiskConfig(stop_loss_pct=0.10, trailing_stop_pct=0.03)
        rm  = RiskManager(cfg)
        # Price rose to 110, then pulled back to 106 (4 % below peak → > 3 %)
        triggered, _ = rm.apply_stop_loss(
            entry_price=100, current_price=106.5,
            position=1, highest_price=110
        )
        assert triggered is True   # 110 × (1 - 0.03) = 106.7 > 106.5

    def test_trailing_stop_does_not_trigger_when_not_set(self):
        cfg = RiskConfig(stop_loss_pct=0.10, trailing_stop_pct=None)
        rm  = RiskManager(cfg)
        triggered, _ = rm.apply_stop_loss(
            entry_price=100, current_price=106.5,
            position=1, highest_price=110
        )
        # Fixed stop is 90; price 106.5 is above → no trigger
        assert triggered is False

    def test_short_stop_triggers_above_stop_price(self):
        cfg = RiskConfig(stop_loss_pct=0.03)
        rm  = RiskManager(cfg)
        triggered, _ = rm.apply_stop_loss(
            entry_price=100, current_price=103.5,
            position=-1, highest_price=100
        )
        assert triggered is True

    def test_flat_position_never_triggers(self, rm):
        triggered, _ = rm.apply_stop_loss(
            entry_price=100, current_price=50,
            position=0, highest_price=100
        )
        assert triggered is False

    def test_zero_entry_price_returns_no_trigger(self, rm):
        triggered, _ = rm.apply_stop_loss(
            entry_price=0, current_price=100,
            position=1, highest_price=0
        )
        assert triggered is False


# ── aggressive_variant() tests ────────────────────────────────────────

class TestAggressiveVariant:
    def test_returns_new_risk_manager_instance(self, rm):
        aggressive = rm.aggressive_variant()
        assert isinstance(aggressive, RiskManager)
        assert aggressive is not rm

    def test_aggressive_leverage_is_4(self, rm):
        assert rm.aggressive_variant().config.max_leverage == 4.0

    def test_aggressive_position_size_pct_is_98(self, rm):
        assert rm.aggressive_variant().config.position_size_pct == 0.98

    def test_aggressive_stop_loss_is_5_pct(self, rm):
        assert rm.aggressive_variant().config.stop_loss_pct == 0.05

    def test_aggressive_trailing_stop_is_2_pct(self, rm):
        assert rm.aggressive_variant().config.trailing_stop_pct == 0.02

    def test_aggressive_mode_flag_set(self, rm):
        assert rm.aggressive_variant().config.aggressive_mode is True
