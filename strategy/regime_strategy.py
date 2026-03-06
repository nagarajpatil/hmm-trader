"""Regime-based strategy dispatcher."""
from __future__ import annotations

import pandas as pd

from strategy.confirmations import ConfirmationEngine


class RegimeStrategy:
    """
    Dispatches entry / exit decisions based on the detected regime.

    Regime → target position:
      strong_bull  →  LONG  (7/8 confirmations required)
      bull         →  LONG  (7/8 confirmations required)
      neutral_bull →  LONG  (6/8 confirmations, smaller size)
      neutral      →  FLAT  (no new positions)
      neutral_bear →  FLAT  (close any open long)
      bear         →  SHORT (if allow_short=True, else FLAT)
      crash        →  FLAT  (close all — capital preservation)
    """

    # Base signal for each regime before confirmation filter
    _REGIME_TARGET: dict[str, int] = {
        "strong_bull":  1,
        "bull":         1,
        "neutral_bull": 1,
        "neutral":      0,
        "neutral_bear": 0,
        "bear":        -1,
        "crash":        0,
    }

    _DEFAULT_MIN_CONFIRMATIONS: dict[str, int] = {
        "strong_bull":  7,
        "bull":         7,
        "neutral_bull": 6,
        # These regimes never produce entries (target=0 or short disabled)
        "neutral":      8,
        "neutral_bear": 8,
        "bear":         7,
        "crash":        8,
    }

    # Regimes that should trigger an immediate exit of a long position
    _EXIT_TRIGGER_REGIMES: frozenset[str] = frozenset(
        {"neutral_bear", "bear", "crash"}
    )

    def __init__(
        self,
        confirmation_engine: ConfirmationEngine,
        allow_short: bool = False,
        min_confirmations: dict[str, int] | None = None,
    ) -> None:
        self.ce = confirmation_engine
        self.allow_short = allow_short
        self.min_conf = min_confirmations or dict(self._DEFAULT_MIN_CONFIRMATIONS)

    def signal(
        self,
        row: pd.Series,
        regime: str,
        current_position: int,
    ) -> tuple[int, str]:
        """
        Compute target position for the current bar.

        Returns (target_position, reason_string).
        target_position: -1=short, 0=flat, 1=long
        """
        target = self._REGIME_TARGET.get(regime, 0)

        # If shorts are disallowed, map -1 → 0
        if not self.allow_short and target == -1:
            target = 0

        if target == 0:
            return 0, f"Flat — regime={regime}"

        # Run confirmation gate
        required = self.min_conf.get(regime, 7)
        confirmed, passed, failed = self.ce.check_all(row, regime, required=required)

        if not confirmed:
            return (
                0,
                f"Confirmation failed ({len(passed)}/{required} passed): "
                f"missing {failed[:3]}",
            )

        direction = "LONG" if target == 1 else "SHORT"
        return (
            target,
            f"{direction} signal — regime={regime}, "
            f"{len(passed)}/8 confirmations",
        )

    def should_exit(
        self,
        current_position: int,
        current_regime: str,
        entry_regime: str,
    ) -> tuple[bool, str]:
        """
        Decide whether to exit the current position immediately.

        Exits when regime flips to neutral_bear, bear, or crash.
        Returns (should_exit, reason).
        """
        if current_position == 0:
            return False, "No open position"

        if current_regime in self._EXIT_TRIGGER_REGIMES:
            return (
                True,
                f"Regime flipped to '{current_regime}' — exiting "
                f"(entered in '{entry_regime}')",
            )

        return False, "Hold position"
