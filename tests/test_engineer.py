"""Tests for features/engineer.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.engineer import FeatureEngineer


# ── Fixture helpers ───────────────────────────────────────────────────

def _make_ohlcv(n: int = 300) -> pd.DataFrame:
    rng    = np.random.default_rng(0)
    dates  = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    prices = 100 + np.cumsum(rng.normal(0, 1, n))
    return pd.DataFrame(
        {
            "open":   prices + rng.uniform(-1, 1, n),
            "high":   prices + np.abs(rng.uniform(0, 2, n)),
            "low":    prices - np.abs(rng.uniform(0, 2, n)),
            "close":  prices,
            "volume": np.abs(rng.normal(1_000, 100, n)),
            "symbol": "TEST",
        },
        index=dates,
    )


@pytest.fixture
def engineer() -> FeatureEngineer:
    return FeatureEngineer()


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return _make_ohlcv()


# ── compute() tests ───────────────────────────────────────────────────

class TestComputeColumns:
    def test_has_all_nine_feature_columns(self, engineer, ohlcv):
        out = engineer.compute(ohlcv)
        for col in FeatureEngineer.FEATURE_COLUMNS:
            assert col in out.columns, f"Missing column: {col}"

    def test_has_auxiliary_close_ma_20(self, engineer, ohlcv):
        out = engineer.compute(ohlcv)
        assert "close_ma_20" in out.columns

    def test_has_auxiliary_range_norm_median(self, engineer, ohlcv):
        out = engineer.compute(ohlcv)
        assert "range_norm_median" in out.columns


class TestComputeNoNaN:
    def test_no_nan_in_output(self, engineer, ohlcv):
        out = engineer.compute(ohlcv)
        assert not out[FeatureEngineer.FEATURE_COLUMNS].isna().any().any()


class TestLogReturn:
    def test_log_return_correctness(self, engineer, ohlcv):
        out    = engineer.compute(ohlcv)
        closes = ohlcv["close"]

        # Find first valid index after NaN rows dropped
        first_valid = out.index[0]
        prev_idx    = ohlcv.index.get_loc(first_valid) - 1
        expected    = float(np.log(closes.iloc[prev_idx + 1] / closes.iloc[prev_idx]))
        actual      = float(out["log_return"].iloc[0])

        assert abs(actual - expected) < 1e-10, (
            f"log_return mismatch: expected {expected}, got {actual}"
        )


class TestRSI:
    def test_rsi_scaled_to_0_1(self, engineer, ohlcv):
        out = engineer.compute(ohlcv)
        assert out["rsi_14"].between(0.0, 1.0).all(), (
            "rsi_14 values outside [0, 1]"
        )


class TestVolatility:
    def test_volatility5_uses_only_past_data(self, engineer, ohlcv):
        """
        volatility_5 at bar t = std of log_returns[t-4 .. t].
        This is purely historical — no look-ahead.
        We verify by computing manually on a slice and comparing.
        """
        out     = engineer.compute(ohlcv)
        log_ret = out["log_return"]

        # Pick bar at position 5 in the output (well past the warm-up)
        target_idx = 5
        ts         = out.index[target_idx]
        expected   = float(log_ret.iloc[target_idx - 4:target_idx + 1].std())
        actual     = float(out["volatility_5"].iloc[target_idx])

        assert abs(actual - expected) < 1e-10


# ── train_test_split() tests ──────────────────────────────────────────

class TestTrainTestSplit:
    def test_default_70_30_split(self, engineer, ohlcv):
        out        = engineer.compute(ohlcv)
        train, test = engineer.train_test_split(out)
        n          = len(out)
        assert len(train) == int(n * 0.70)
        assert len(test)  == n - int(n * 0.70)

    def test_time_ordered_split(self, engineer, ohlcv):
        out         = engineer.compute(ohlcv)
        train, test = engineer.train_test_split(out)
        assert train.index[-1] < test.index[0], (
            "Train set ends after test set starts — look-ahead!"
        )

    def test_no_overlap_between_splits(self, engineer, ohlcv):
        out         = engineer.compute(ohlcv)
        train, test = engineer.train_test_split(out)
        overlap     = train.index.intersection(test.index)
        assert len(overlap) == 0


# ── fit_scaler / transform tests ─────────────────────────────────────

class TestScaler:
    def test_transform_raises_if_not_fitted(self, engineer, ohlcv):
        out = engineer.compute(ohlcv)
        with pytest.raises(RuntimeError, match="fit_scaler"):
            engineer.transform(out)

    def test_transform_returns_2d_array(self, engineer, ohlcv):
        out          = engineer.compute(ohlcv)
        train, _     = engineer.train_test_split(out)
        engineer.fit_scaler(train)
        X = engineer.transform(out)
        assert X.ndim == 2
        assert X.shape[1] == len(FeatureEngineer.FEATURE_COLUMNS)

    def test_scaler_fit_on_train_only(self, engineer, ohlcv):
        """
        Scaler mean/std should match train set statistics,
        not the full dataset — verifies no look-ahead in scaling.
        """
        out          = engineer.compute(ohlcv)
        train, _     = engineer.train_test_split(out)
        engineer.fit_scaler(train)

        train_raw_mean = train[FeatureEngineer.FEATURE_COLUMNS].mean().values
        scaler_mean    = engineer._scaler.mean_

        np.testing.assert_allclose(train_raw_mean, scaler_mean, rtol=1e-5)
