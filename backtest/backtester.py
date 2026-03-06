"""Vectorised backtester with realistic trade simulation."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from strategy.regime_strategy import RegimeStrategy


@dataclass
class BacktestResult:
    """All metrics and artefacts produced by a backtest run."""
    total_return:     float          # e.g. 0.65 = 65 %
    alpha_vs_bh:      float          # strategy return − buy-and-hold return
    sharpe_ratio:     float          # annualised
    max_drawdown:     float          # positive, e.g. 0.41 = 41 %
    win_rate:         float          # fraction of profitable trades
    n_trades:         int
    avg_trade_return: float
    avg_hold_periods: float          # average bars held per trade
    equity_curve:     pd.Series      # portfolio value per bar
    trade_log:        pd.DataFrame   # one row per trade
    regime_overlay:   pd.Series      # regime label per bar


class Backtester:
    """
    Sequential bar-by-bar backtest engine.

    Rules:
    - Signals generated at bar t using close[t] (no look-ahead).
    - Position entered at close[t] — same bar the signal fires.
    - P&L accrues from close[t] to close[t+1].
    - Commission and slippage applied on both entry and exit.
    - Cooldown enforced: no re-entry for cooldown_periods bars after exit.
    - Hysteresis: min_hold_periods must elapse before a forced exit fires.
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        leverage: float = 1.0,
        cooldown_periods: int = 48,
        min_hold_periods: int = 4,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        periods_per_year: int = 252,
    ) -> None:
        self.initial_capital  = initial_capital
        self.leverage         = leverage
        self.cooldown_periods = cooldown_periods
        self.min_hold_periods = min_hold_periods
        self.commission_pct   = commission_pct
        self.slippage_pct     = slippage_pct
        self.periods_per_year = periods_per_year

    # ------------------------------------------------------------------
    # Main backtest loop
    # ------------------------------------------------------------------

    def run(
        self,
        labeled_df: pd.DataFrame,
        strategy: RegimeStrategy,
        symbol: str,
    ) -> BacktestResult:
        """
        Run the full backtest.  Returns a BacktestResult.

        labeled_df must contain: open, high, low, close, volume,
        all feature columns, and a 'regime' column.
        """
        df = labeled_df.reset_index(drop=False)
        closes  = df["close"].to_numpy(dtype=float)
        regimes = df["regime"].tolist() if "regime" in df.columns else ["neutral"] * len(df)
        n       = len(df)

        capital       = self.initial_capital
        position      = 0       # -1, 0, 1
        entry_price   = 0.0
        entry_regime  = ""
        entry_bar     = -1
        hold_count    = 0
        last_exit_bar = -(self.cooldown_periods + 1)  # allows entry at bar 0

        equity_arr  = np.full(n, np.nan)
        regime_list : list[str] = []
        trades      : list[dict] = []

        for i in range(n):
            price  = closes[i]
            regime = str(regimes[i])
            regime_list.append(regime)

            # ── Mark-to-market P&L for open position ──────────────────
            if position != 0 and i > 0:
                prev_price  = closes[i - 1]
                bar_ret_pct = (price - prev_price) / prev_price * position * self.leverage
                capital    *= (1.0 + bar_ret_pct)

            equity_arr[i] = capital

            # ── Increment hold counter ─────────────────────────────────
            if position != 0:
                hold_count += 1

            # ── Exit check (regime flip, after min hold) ───────────────
            if position != 0 and hold_count >= self.min_hold_periods:
                should_exit, reason = strategy.should_exit(
                    position, regime, entry_regime
                )
                if should_exit:
                    cost         = capital * (self.commission_pct + self.slippage_pct)
                    capital     -= cost
                    equity_arr[i] = capital

                    trade_ret = (price - entry_price) / entry_price * position
                    trades.append(
                        self._trade_record(
                            df, entry_bar, i,
                            entry_price, price, position,
                            trade_ret, hold_count, reason,
                        )
                    )

                    position      = 0
                    hold_count    = 0
                    last_exit_bar = i
                    continue  # skip entry on same bar as exit

            # ── Entry check (only when flat and out of cooldown) ───────
            in_cooldown = (i - last_exit_bar) <= self.cooldown_periods
            if position == 0 and not in_cooldown:
                row    = df.iloc[i]
                target, reason = strategy.signal(row, regime, position)

                if target != 0:
                    cost       = capital * (self.commission_pct + self.slippage_pct)
                    capital   -= cost
                    equity_arr[i] = capital

                    position     = target
                    entry_price  = price
                    entry_regime = regime
                    entry_bar    = i
                    hold_count   = 0

        # ── Close any open position at end ────────────────────────────
        if position != 0:
            last_price = closes[-1]
            cost       = capital * (self.commission_pct + self.slippage_pct)
            capital   -= cost
            equity_arr[-1] = capital

            trade_ret = (last_price - entry_price) / entry_price * position
            trades.append(
                self._trade_record(
                    df, entry_bar, n - 1,
                    entry_price, last_price, position,
                    trade_ret, hold_count, "end_of_backtest",
                )
            )

        # ── Build results ──────────────────────────────────────────────
        equity_series = pd.Series(equity_arr, index=labeled_df.index)

        trade_log = (
            pd.DataFrame(trades)
            if trades
            else pd.DataFrame(columns=[
                "entry_bar", "exit_bar", "entry_time", "exit_time",
                "entry_price", "exit_price", "position",
                "return", "hold_periods", "exit_reason",
            ])
        )

        win_rate         = float((trade_log["return"] > 0).mean()) if len(trade_log) else 0.0
        avg_trade_return = float(trade_log["return"].mean())       if len(trade_log) else 0.0
        avg_hold         = float(trade_log["hold_periods"].mean())  if len(trade_log) else 0.0

        daily_returns  = equity_series.pct_change().dropna()
        sharpe         = self._calc_sharpe(daily_returns)
        max_dd         = self._calc_max_drawdown(equity_series)
        # Use equity_series span for consistency with compare_to_buyhold
        total_return   = (equity_series.iloc[-1] - equity_series.iloc[0]) / equity_series.iloc[0]
        alpha          = self.compare_to_buyhold(equity_series, labeled_df["close"])

        return BacktestResult(
            total_return     = total_return,
            alpha_vs_bh      = alpha,
            sharpe_ratio     = sharpe,
            max_drawdown     = max_dd,
            win_rate         = win_rate,
            n_trades         = len(trade_log),
            avg_trade_return = avg_trade_return,
            avg_hold_periods = avg_hold,
            equity_curve     = equity_series,
            trade_log        = trade_log,
            regime_overlay   = pd.Series(regime_list, index=labeled_df.index),
        )

    # ------------------------------------------------------------------
    # Metrics helpers
    # ------------------------------------------------------------------

    def _calc_sharpe(self, returns: pd.Series) -> float:
        """Annualised Sharpe ratio.  Returns 0.0 when std == 0."""
        sigma = float(returns.std())
        if sigma == 0.0:
            return 0.0
        return float(returns.mean() / sigma * np.sqrt(self.periods_per_year))

    def _calc_max_drawdown(self, equity: pd.Series) -> float:
        """Peak-to-trough max drawdown (positive, e.g. 0.41 = 41 %)."""
        rolling_peak = equity.expanding().max()
        drawdown     = (equity - rolling_peak) / rolling_peak
        return float(-drawdown.min())

    def compare_to_buyhold(
        self,
        equity: pd.Series,
        prices: pd.Series,
    ) -> float:
        """Alpha = strategy_return − buy-and-hold_return."""
        strategy_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]
        bh_return       = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]
        return float(strategy_return - bh_return)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _trade_record(
        df: pd.DataFrame,
        entry_bar: int,
        exit_bar: int,
        entry_price: float,
        exit_price: float,
        position: int,
        trade_ret: float,
        hold_periods: int,
        exit_reason: str,
    ) -> dict:
        idx_col = df.columns[0] if "index" in df.columns else None
        entry_time = (
            df.iloc[entry_bar][idx_col] if idx_col else entry_bar
        ) if entry_bar >= 0 else None
        exit_time = (
            df.iloc[exit_bar][idx_col] if idx_col else exit_bar
        ) if exit_bar >= 0 else None
        return {
            "entry_bar":   entry_bar,
            "exit_bar":    exit_bar,
            "entry_time":  entry_time,
            "exit_time":   exit_time,
            "entry_price": entry_price,
            "exit_price":  exit_price,
            "position":    position,
            "return":      trade_ret,
            "hold_periods": hold_periods,
            "exit_reason": exit_reason,
        }
