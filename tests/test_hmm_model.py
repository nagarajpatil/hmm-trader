"""Tests for models/hmm_model.py — all data is synthetic."""
from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.hmm_model import RegimeHMM


# ── Fixture helpers ───────────────────────────────────────────────────

def _make_X(n: int = 400, n_feat: int = 9, seed: int = 7) -> np.ndarray:
    """Random feature matrix (already 'scaled', zero-mean ≈)."""
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (n, n_feat))


@pytest.fixture
def X() -> np.ndarray:
    return _make_X()


@pytest.fixture
def fitted_model(X) -> RegimeHMM:
    model = RegimeHMM(n_states=7, n_iter=50, random_state=42)
    model.fit(X, symbol="BTC-USD", train_end_date=date(2023, 6, 1))
    return model


# ── fit() tests ───────────────────────────────────────────────────────

class TestFit:
    def test_returns_self_for_chaining(self, X):
        model  = RegimeHMM(n_states=7, n_iter=20, random_state=42)
        result = model.fit(X, symbol="BTC-USD", train_end_date=date(2023, 1, 1))
        assert result is model

    def test_train_end_date_stored_in_metadata(self, X):
        train_end = date(2024, 3, 15)
        model     = RegimeHMM(n_states=7, n_iter=20, random_state=42)
        model.fit(X, symbol="SPY", train_end_date=train_end)
        assert model.metadata()["train_end_date"] == train_end

    def test_symbol_stored_in_metadata(self, X):
        model = RegimeHMM(n_states=7, n_iter=20, random_state=42)
        model.fit(X, symbol="QQQ", train_end_date=date(2023, 1, 1))
        assert model.metadata()["symbol"] == "QQQ"


# ── predict() tests ───────────────────────────────────────────────────

class TestPredict:
    def test_raises_when_not_fitted(self, X):
        model = RegimeHMM()
        with pytest.raises(RuntimeError, match="fit"):
            model.predict(X)

    def test_returns_list(self, fitted_model, X):
        result = fitted_model.predict(X)
        assert isinstance(result, list)

    def test_length_matches_input_rows(self, fitted_model, X):
        result = fitted_model.predict(X)
        assert len(result) == len(X)

    def test_all_labels_are_valid_regime_strings(self, fitted_model, X):
        valid  = set(RegimeHMM.REGIME_LABELS)
        result = fitted_model.predict(X)
        for lbl in result:
            assert lbl in valid, f"Invalid regime label: {lbl}"


# ── Regime label ordering ─────────────────────────────────────────────

class TestRegimeLabelOrdering:
    def test_strong_bull_has_highest_mean_return(self, fitted_model, X):
        """
        After sorting, the state mapped to 'strong_bull' must have the
        highest mean log_return (col 0) among all states.
        """
        state_to_regime = fitted_model._state_to_regime
        means           = fitted_model._model.means_[:, 0]

        # Find the state index labelled 'strong_bull'
        sb_state = [s for s, r in state_to_regime.items() if r == "strong_bull"]
        assert len(sb_state) == 1
        sb_mean  = means[sb_state[0]]

        for state_idx, mean in enumerate(means):
            assert mean <= sb_mean + 1e-9, (
                f"State {state_idx} has higher mean ({mean:.6f}) "
                f"than strong_bull state ({sb_mean:.6f})"
            )

    def test_crash_has_lowest_mean_return(self, fitted_model, X):
        state_to_regime = fitted_model._state_to_regime
        means           = fitted_model._model.means_[:, 0]

        crash_state = [s for s, r in state_to_regime.items() if r == "crash"]
        assert len(crash_state) == 1
        crash_mean  = means[crash_state[0]]

        for state_idx, mean in enumerate(means):
            assert mean >= crash_mean - 1e-9


# ── current_regime() tests ────────────────────────────────────────────

class TestCurrentRegime:
    def test_returns_tuple_of_str_and_float(self, fitted_model, X):
        result = fitted_model.current_regime(X)
        assert isinstance(result, tuple) and len(result) == 2
        assert isinstance(result[0], str)
        assert isinstance(result[1], float)

    def test_confidence_in_unit_interval(self, fitted_model, X):
        _, conf = fitted_model.current_regime(X)
        assert 0.0 <= conf <= 1.0

    def test_regime_is_valid_label(self, fitted_model, X):
        regime, _ = fitted_model.current_regime(X)
        assert regime in RegimeHMM.REGIME_LABELS


# ── predict_proba() tests ─────────────────────────────────────────────

class TestPredictProba:
    def test_shape_is_n_samples_by_n_states(self, fitted_model, X):
        proba = fitted_model.predict_proba(X)
        assert proba.shape == (len(X), fitted_model.n_states)

    def test_rows_sum_to_one(self, fitted_model, X):
        proba = fitted_model.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


# ── regime_stats() tests ──────────────────────────────────────────────

class TestRegimeStats:
    def test_returns_dataframe_with_required_columns(self, fitted_model, X):
        stats = fitted_model.regime_stats(X)
        assert isinstance(stats, pd.DataFrame)
        for col in ("mean_return", "volatility", "frequency", "sharpe"):
            assert col in stats.columns, f"Missing column: {col}"

    def test_frequencies_sum_to_one(self, fitted_model, X):
        stats = fitted_model.regime_stats(X)
        assert abs(stats["frequency"].sum() - 1.0) < 0.01


# ── save / load tests ─────────────────────────────────────────────────

class TestSaveLoad:
    def test_save_then_load_preserves_metadata(self, fitted_model, X):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "model.pkl")
            fitted_model.save(path)

            loaded = RegimeHMM()
            loaded.load(path)

            assert loaded.metadata()["symbol"]         == fitted_model.metadata()["symbol"]
            assert loaded.metadata()["train_end_date"] == fitted_model.metadata()["train_end_date"]
            assert loaded.metadata()["n_states"]       == fitted_model.metadata()["n_states"]

    def test_loaded_model_predicts_consistently(self, fitted_model, X):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "model.pkl")
            fitted_model.save(path)

            loaded  = RegimeHMM().load(path)
            orig    = fitted_model.predict(X)
            reloaded = loaded.predict(X)
            assert orig == reloaded

    def test_load_raises_on_corrupt_file(self, tmp_path):
        bad_path = str(tmp_path / "bad.pkl")
        import joblib
        joblib.dump({"model": None}, bad_path)  # missing keys
        with pytest.raises(ValueError, match="missing keys"):
            RegimeHMM().load(bad_path)
