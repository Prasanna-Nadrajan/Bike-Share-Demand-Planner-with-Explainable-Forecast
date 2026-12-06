"""Feature-based LightGBM forecaster with quantile bounds and TreeSHAP support."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.config import RANDOM_SEED
from src.features import ALL_FEATURE_COLUMNS
from src.models.base import BaseForecaster, ForecastPrediction


class LightGBMForecaster(BaseForecaster):
    """Direct multi-horizon LightGBM point + quantile (q10/q90) forecaster."""

    name = "lightgbm"
    display_name = "Tuned LightGBM (Causal Features)"

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        history_days: int | None = None,
        recency_half_life_days: float | None = 365.0,
        target_transform: str = "log1p",
        objective: str = "regression",
        n_estimators: int = 500,
        learning_rate: float = 0.04,
        num_leaves: int = 31,
        max_depth: int = 7,
        min_child_samples: int = 20,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.feature_cols = list(ALL_FEATURE_COLUMNS if feature_cols is None else feature_cols)
        self.history_days = history_days
        self.recency_half_life_days = recency_half_life_days
        self.target_transform = target_transform
        self.objective = objective
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.random_state = random_state

        self.point_model: LGBMRegressor | None = None
        self.q10_model: LGBMRegressor | None = None
        self.q90_model: LGBMRegressor | None = None
        self._explainer: Any = None
        self._fit_seconds: float = 0.0
        self.conformal_margin: float = 0.0

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        if self.target_transform == "log1p":
            return np.log1p(np.clip(y, 0.0, None))
        return y.astype(float)

    def _inverse_y(self, z: np.ndarray) -> np.ndarray:
        if self.target_transform == "log1p":
            return np.clip(np.expm1(z), 0.0, None)
        return np.clip(z, 0.0, None)

    def _sample_weights(self, train_sub: pd.DataFrame) -> np.ndarray | None:
        if self.recency_half_life_days is None:
            return None
        max_day = float(train_sub["day_index"].max())
        age = max_day - train_sub["day_index"].to_numpy(dtype=float)
        return np.power(0.5, age / self.recency_half_life_days)

    def _make_lgbm(self, objective: str, alpha: float | None = None) -> LGBMRegressor:
        params: dict[str, Any] = {
            "objective": objective,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "random_state": self.random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        if alpha is not None:
            params["alpha"] = alpha
        return LGBMRegressor(**params)

    def fit(self, train_df: pd.DataFrame, fit_quantiles: bool = True) -> None:
        """Train point and optional q10/q90 models strictly on pre-evaluation data."""
        t0 = time.perf_counter()
        train_sub = train_df.sort_values("timestamp").copy()
        if self.history_days is not None:
            max_day = int(train_sub["day_index"].max())
            train_sub = train_sub[train_sub["day_index"] > max_day - self.history_days]

        X = train_sub[self.feature_cols]
        y_raw = train_sub["cnt"].to_numpy(dtype=float)
        y_target = self._transform_y(y_raw)
        weights = self._sample_weights(train_sub)

        point_obj = "poisson" if self.target_transform == "poisson" else self.objective
        self.point_model = self._make_lgbm(point_obj)
        self.point_model.fit(X, y_target, sample_weight=weights)

        if fit_quantiles:
            self.q10_model = self._make_lgbm("quantile", alpha=0.10)
            self.q90_model = self._make_lgbm("quantile", alpha=0.90)
            self.q10_model.fit(X, y_raw, sample_weight=weights)
            self.q90_model.fit(X, y_raw, sample_weight=weights)

        self._explainer = None
        self._fit_seconds = time.perf_counter() - t0

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict point and interval columns for a pre-featurized DataFrame."""
        if self.point_model is None:
            raise RuntimeError("LightGBMForecaster must be fitted before predicting.")
        X = df[self.feature_cols]
        raw_pred = self.point_model.predict(X)
        y_pred = self._inverse_y(raw_pred)

        if self.q10_model is not None and self.q90_model is not None:
            q10_raw = np.clip(self.q10_model.predict(X), 0.0, None)
            q90_raw = np.clip(self.q90_model.predict(X), 0.0, None)
            spread = np.maximum(q90_raw - q10_raw, 10.0)
            pad = self.conformal_margin * spread
            y_low = np.clip(q10_raw - pad, 0.0, None)
            y_high = np.clip(q90_raw + pad, 0.0, None)
            y_low = np.minimum(y_low, y_pred)
            y_high = np.maximum(y_high, y_pred)
        else:
            y_low = y_pred.copy()
            y_high = y_pred.copy()

        return pd.DataFrame(
            {
                "dteday": df["dteday"].values,
                "hr": df["hr"].astype(int).values,
                "timestamp": df["timestamp"].values,
                "y_pred": y_pred,
                "y_low": y_low,
                "y_high": y_high,
            }
        )

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        target_dates: list[str],
    ) -> ForecastPrediction:
        """Generate rolling 24h predictions across `target_dates`."""
        t0 = time.perf_counter()
        sub = full_df[full_df["dteday"].isin(target_dates)].sort_values("timestamp").copy()
        out = self.predict_frame(sub)
        elapsed = time.perf_counter() - t0
        return ForecastPrediction(
            df=out.sort_values(["dteday", "hr"]).reset_index(drop=True),
            model_name=self.name,
            fit_seconds=self._fit_seconds,
            predict_seconds=elapsed,
        )

    def raw_margin_and_shap(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
        """Return (shap_matrix_model_space, expected_value, model_space_pred, rental_pred)."""
        import shap

        if self.point_model is None:
            raise RuntimeError("LightGBMForecaster must be fitted before computing SHAP.")
        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.point_model)

        X = df[self.feature_cols]
        shap_vals = np.asarray(self._explainer.shap_values(X), dtype=float)
        base_val = float(np.asarray(self._explainer.expected_value).reshape(-1)[0])
        if self.target_transform == "poisson":
            z_pred = np.asarray(self.point_model.predict(X, raw_score=True), dtype=float)
            y_pred = np.clip(np.asarray(self.point_model.predict(X), dtype=float), 0.0, None)
        else:
            z_pred = np.asarray(self.point_model.predict(X), dtype=float)
            y_pred = self._inverse_y(z_pred)
        return shap_vals, base_val, z_pred, y_pred
