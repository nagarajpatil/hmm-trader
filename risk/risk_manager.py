"""Position sizing, halt logic, and stop-loss management."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class RiskConfig:
    max_leverage:            float          = 2.5
    max_daily_loss_pct:      float          = 0.05   # 5 % of capital
    max_drawdown_halt_pct:   float          = 0.15   # halt at 15 % drawdown
    position_size_pct:       float          = 0.95   # use 95 % of capital
    stop_loss_pct:           float          = 0.03   # 3 % stop per trade
    trailing_stop_pct:       Optional[float] = None  # None = disabled
    aggressive_mode:         bool           = False


class RiskManager:
    """
    Manages per-trade sizing, daily-loss halting, and stop-loss logic.
    """

    # Fraction of the regime position to allocate
    _REGIME_SCALE: dict[str, float] = {
        "strong_bull":  1.00,
        "bull":         0.80,
        "neutral_bull": 0.50,
        "neutral":      0.00,
        "neutral_bear": 0.00,
        "bear":         0.50,   # short position — same size as neutral_bull
        "crash":        0.00,
    }

    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def position_size(
        self,
        capital: float,
        price: float,
        leverage: float,
        regime: str,
    ) -> float:
        """
        Dollar amount to allocate for a new position.

        Scales by regime strength and caps at max_leverage.
        Returns 0.0 when price or capital is non-positive.
        """
        if capital <= 0 or price <= 0:
            return 0.0

        scale             = self._REGIME_SCALE.get(regime, 0.0)
        effective_leverage = min(leverage, self.config.max_leverage)
        return capital * self.config.position_size_pct * scale * effective_leverage

    # ------------------------------------------------------------------
    # Halt logic
    # ------------------------------------------------------------------

    def should_halt(
        self,
        daily_pnl_pct: float,
        current_drawdown_pct: float,
    ) -> tuple[bool, str]:
        """
        Returns (True, reason) if either halt condition is triggered.
        daily_pnl_pct       — negative means a loss (e.g. -0.06)
        current_drawdown_pct — positive fraction (e.g. 0.16)
        """
        if daily_pnl_pct < -self.config.max_daily_loss_pct:
            return (
                True,
                f"Daily loss {daily_pnl_pct:.2%} exceeds limit "
                f"{self.config.max_daily_loss_pct:.2%}",
            )
        if current_drawdown_pct > self.config.max_drawdown_halt_pct:
            return (
                True,
                f"Drawdown {current_drawdown_pct:.2%} exceeds halt "
                f"threshold {self.config.max_drawdown_halt_pct:.2%}",
            )
        return False, "No halt condition triggered"

    # ------------------------------------------------------------------
    # Stop-loss
    # ------------------------------------------------------------------

    def apply_stop_loss(
        self,
        entry_price: float,
        current_price: float,
        position: int,
        highest_price: float,
    ) -> tuple[bool, str]:
        """
        Check fixed stop-loss and optional trailing stop.

        position: 1=long, -1=short, 0=flat (always returns False).
        highest_price: peak price since entry (for trailing stop).
        Returns (stop_triggered, reason).
        """
        if position == 0 or entry_price <= 0:
            return False, "No active position"

        if position == 1:  # ── Long ──────────────────────────────────
            fixed_stop = entry_price * (1.0 - self.config.stop_loss_pct)
            if current_price <= fixed_stop:
                return (
                    True,
                    f"Fixed stop-loss triggered: price {current_price:.4f} "
                    f"≤ stop {fixed_stop:.4f}",
                )
            if self.config.trailing_stop_pct is not None:
                trail_stop = highest_price * (1.0 - self.config.trailing_stop_pct)
                if current_price <= trail_stop:
                    return (
                        True,
                        f"Trailing stop triggered: price {current_price:.4f} "
                        f"≤ trail {trail_stop:.4f} "
                        f"(peak={highest_price:.4f})",
                    )

        elif position == -1:  # ── Short ─────────────────────────────
            fixed_stop = entry_price * (1.0 + self.config.stop_loss_pct)
            if current_price >= fixed_stop:
                return (
                    True,
                    f"Short fixed stop-loss triggered: price {current_price:.4f} "
                    f"≥ stop {fixed_stop:.4f}",
                )
            if self.config.trailing_stop_pct is not None:
                # highest_price = lowest price seen (most favourable for short)
                trail_stop = highest_price * (1.0 + self.config.trailing_stop_pct)
                if current_price >= trail_stop:
                    return (
                        True,
                        f"Short trailing stop triggered: price {current_price:.4f} "
                        f"≥ trail {trail_stop:.4f}",
                    )

        return False, "No stop triggered"

    # ------------------------------------------------------------------
    # Aggressive variant
    # ------------------------------------------------------------------

    def aggressive_variant(self) -> "RiskManager":
        """
        Returns a new RiskManager configured for aggressive trading:
          leverage         → 4.0
          position_size_pct → 0.98
          stop_loss_pct    → 0.05
          trailing_stop_pct → 0.02
        """
        cfg = RiskConfig(
            max_leverage          = 4.0,
            max_daily_loss_pct    = self.config.max_daily_loss_pct,
            max_drawdown_halt_pct = self.config.max_drawdown_halt_pct,
            position_size_pct     = 0.98,
            stop_loss_pct         = 0.05,
            trailing_stop_pct     = 0.02,
            aggressive_mode       = True,
        )
        return RiskManager(cfg)
