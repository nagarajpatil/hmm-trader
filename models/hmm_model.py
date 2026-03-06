"""GaussianHMM wrapper for market regime detection."""
from __future__ import annotations

from datetime import date
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from hmmlearn import hmm


class RegimeHMM:
    """
    7-state Gaussian HMM for market regime detection.

    After fitting, states are labelled by their mean log-return
    (column 0 of X) in descending order:
      0 → strong_bull … 6 → crash
    This ensures consistent labels across retraining runs.
    """

    N_STATES = 7

    REGIME_LABELS = [
        "strong_bull", "bull", "neutral_bull",
        "neutral", "neutral_bear", "bear", "crash",
    ]

    def __init__(
        self,
        n_states: int = 7,
        n_iter: int = 100,
        covariance_type: str = "full",
        random_state: int = 42,
    ) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        self.covariance_type = covariance_type
        self.random_state = random_state

        self._model: Optional[hmm.GaussianHMM] = None
        self._state_to_regime: dict[int, str] = {}
        self._trained_on: Optional[str] = None
        self._train_end_date: Optional[date] = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        symbol: str,
        train_end_date: date,
    ) -> "RegimeHMM":
        """
        Fit GaussianHMM on feature matrix X.

        States are sorted by mean log-return (column 0) descending
        and mapped to REGIME_LABELS.  Returns self for chaining.
        """
        model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        model.fit(X)
        self._model = model
        self._trained_on = symbol
        self._train_end_date = train_end_date

        # Label states: sort by mean log_return (col 0) descending
        mean_returns = model.means_[:, 0]
        sorted_indices = np.argsort(mean_returns)[::-1]  # high → low
        self._state_to_regime = {
            int(state): self.REGIME_LABELS[rank]
            for rank, state in enumerate(sorted_indices)
        }

        return self

    def predict(self, X: np.ndarray) -> list[str]:
        """Predict regime label for each row of X."""
        self._assert_fitted()
        states = self._model.predict(X)  # type: ignore[union-attr]
        return [self._state_to_regime[int(s)] for s in states]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Posterior probabilities, shape (n_samples, n_states)."""
        self._assert_fitted()
        return self._model.predict_proba(X)  # type: ignore[union-attr]

    def current_regime(self, X: np.ndarray) -> tuple[str, float]:
        """
        Regime of the LAST row of X.

        Returns (regime_label, confidence_probability).
        """
        proba = self.predict_proba(X)
        last = proba[-1]
        best_state = int(np.argmax(last))
        return self._state_to_regime[best_state], float(last[best_state])

    def regime_stats(self, X: np.ndarray) -> pd.DataFrame:
        """
        Summary table with columns:
          mean_return  (annualised assuming hourly bars × 8760)
          volatility   (annualised)
          frequency    (fraction of samples)
          sharpe       (annualised Sharpe)
        Indexed by regime label.
        """
        self._assert_fitted()
        regimes = self.predict(X)
        log_returns = X[:, 0]
        n_total = len(regimes)

        rows = []
        for label in self.REGIME_LABELS:
            mask = np.array([r == label for r in regimes])
            count = mask.sum()
            if count == 0:
                rows.append({
                    "regime": label,
                    "mean_return": 0.0,
                    "volatility": 0.0,
                    "frequency": 0.0,
                    "sharpe": 0.0,
                })
                continue

            ret = log_returns[mask]
            mean_r = float(ret.mean()) * 8760    # annualise hourly
            vol    = float(ret.std()) * np.sqrt(8760)
            freq   = count / n_total
            sharpe = (mean_r / vol) if vol > 0 else 0.0

            rows.append({
                "regime": label,
                "mean_return": mean_r,
                "volatility": vol,
                "frequency": freq,
                "sharpe": sharpe,
            })

        return pd.DataFrame(rows).set_index("regime")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Pickle model + metadata to path via joblib."""
        payload = {
            "model":          self._model,
            "state_to_regime": self._state_to_regime,
            "trained_on":     self._trained_on,
            "train_end_date": self._train_end_date,
            "n_states":       self.n_states,
            "covariance_type": self.covariance_type,
        }
        joblib.dump(payload, path)

    def load(self, path: str) -> "RegimeHMM":
        """Load from joblib pickle.  Validates metadata is present."""
        payload = joblib.load(path)
        required_keys = {
            "model", "state_to_regime", "trained_on",
            "train_end_date", "n_states", "covariance_type",
        }
        missing = required_keys - set(payload.keys())
        if missing:
            raise ValueError(f"Corrupt model file — missing keys: {missing}")

        self._model          = payload["model"]
        self._state_to_regime = payload["state_to_regime"]
        self._trained_on     = payload["trained_on"]
        self._train_end_date = payload["train_end_date"]
        self.n_states        = payload["n_states"]
        self.covariance_type = payload["covariance_type"]
        return self

    def metadata(self) -> dict:
        """Return dict with symbol, train_end_date, n_states, etc."""
        return {
            "symbol":         self._trained_on,
            "train_end_date": self._train_end_date,
            "n_states":       self.n_states,
            "covariance_type": self.covariance_type,
            "state_mapping":  self._state_to_regime,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _assert_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError(
                "Model not fitted — call fit() first."
            )


# ---------------------------------------------------------------------------
# Convenience training pipeline
# ---------------------------------------------------------------------------

def train_hmm(
    symbol: str,
    period_days: int = 730,
    n_states: int = 7,
    save_path: str | None = None,
) -> tuple["RegimeHMM", object, pd.DataFrame]:
    """
    Full training pipeline:
      1. Load OHLCV via MarketDataLoader
      2. Compute features via FeatureEngineer
      3. 70/30 time-based split
      4. Fit scaler on train only
      5. Fit RegimeHMM on train features
      6. Predict regimes on full dataset
      7. Print regime_stats (in-sample + out-of-sample)
      8. Optionally save model

    Returns (model, engineer, labeled_df)
    labeled_df = OHLCV + features + regime column
    """
    from data.loader import MarketDataLoader
    from features.engineer import FeatureEngineer

    loader   = MarketDataLoader()
    engineer = FeatureEngineer()

    df          = loader.fetch(symbol, period_days=period_days)
    featured_df = engineer.compute(df)

    train_df, test_df = engineer.train_test_split(featured_df)

    train_end_date = train_df.index[-1].date()
    test_start     = test_df.index[0].date()
    print(f"\nTrain ends: {train_end_date}  |  Test starts: {test_start}")

    engineer.fit_scaler(train_df)

    X_train = engineer.transform(train_df)
    X_test  = engineer.transform(test_df)
    X_full  = engineer.transform(featured_df)

    model = RegimeHMM(n_states=n_states)
    model.fit(X_train, symbol=symbol, train_end_date=train_end_date)

    # Annotate with regime labels
    regimes    = model.predict(X_full)
    labeled_df = featured_df.copy()
    labeled_df["regime"] = regimes

    # Anti-overfitting check
    is_stats  = model.regime_stats(X_train)
    oos_stats = model.regime_stats(X_test)

    print(f"\n=== {symbol} — In-sample regime stats ===")
    print(is_stats.to_string())

    print(f"\n=== {symbol} — Out-of-sample regime stats ===")
    print(oos_stats.to_string())

    # Flag potential overfit on Sharpe
    is_sharpe  = is_stats["sharpe"].replace(0, np.nan).dropna()
    oos_sharpe = oos_stats["sharpe"].replace(0, np.nan).dropna()
    if len(is_sharpe) and len(oos_sharpe):
        is_mean  = float(is_sharpe.mean())
        oos_mean = float(oos_sharpe.mean())
        if oos_mean < 0.3 * is_mean:
            print(
                f"\n⚠  OVERFIT WARNING: OOS Sharpe ({oos_mean:.2f}) "
                f"< 30% of IS Sharpe ({is_mean:.2f})"
            )

    if save_path:
        model.save(save_path)
        print(f"\nModel saved → {save_path}")

    return model, engineer, labeled_df
