"""Simple seasonal naive baseline: Same Hour Last Week (t - 168h)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster, ForecastPrediction


class SameHourLastWeekBaseline(BaseForecaster):
    """Predicts each hour of tomorrow using the exact rental count 7 days earlier."""

    name = "baseline"
    display_name = "Same Hour Last Week (Baseline)"

    def __init__(self) -> None:
        self._residual_std_by_hr: dict[int, float] = {}
        self._global_std: float = 80.0
        self._fit_seconds: float = 0.0

    def fit(self, train_df: pd.DataFrame) -> None:
        """Estimate historical hourly error dispersion on training data for intervals."""
        t0 = time.perf_counter()
        valid = train_df[train_df["lag_168"].notna() & train_df["is_observed"]].copy()
        valid["res"] = valid["cnt"] - valid["lag_168"]
        std_map = valid.groupby("hr")["res"].std().dropna().to_dict()
        self._residual_std_by_hr = {int(k): float(v) for k, v in std_map.items()}
        self._global_std = float(valid["res"].std()) if len(valid) > 0 else 80.0
        self._fit_seconds = time.perf_counter() - t0

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        target_dates: list[str],
    ) -> ForecastPrediction:
        """Copy exact cnt from D - 7 days at the same hour."""
        t0 = time.perf_counter()
        sub = full_df[full_df["dteday"].isin(target_dates)].copy()
        y_pred = np.clip(sub["lag_168"].to_numpy(dtype=float), 0.0, None)
        stds = np.array(
            [self._residual_std_by_hr.get(int(h), self._global_std) for h in sub["hr"]],
            dtype=float,
        )
        # 80% normal quantile (~1.2816 sigma)
        y_low = np.clip(y_pred - 1.2816 * stds, 0.0, None)
        y_high = y_pred + 1.2816 * stds

        out = pd.DataFrame(
            {
                "dteday": sub["dteday"].values,
                "hr": sub["hr"].astype(int).values,
                "timestamp": sub["timestamp"].values,
                "y_pred": y_pred,
                "y_low": y_low,
                "y_high": y_high,
            }
        )
        elapsed = time.perf_counter() - t0
        return ForecastPrediction(
            df=out.sort_values(["dteday", "hr"]).reset_index(drop=True),
            model_name=self.name,
            fit_seconds=self._fit_seconds,
            predict_seconds=elapsed,
        )
