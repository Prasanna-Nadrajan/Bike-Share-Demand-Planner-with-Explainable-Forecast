"""Classical additive time-series model (Prophet with conditional daily seasonalities)."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster, ForecastPrediction

# Silence verbose cmdstanpy / prophet logging
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


class ProphetForecaster(BaseForecaster):
    """Prophet additive model with workday/weekend daily seasonality and weather regressors."""

    name = "prophet"
    display_name = "Prophet (Classical Time Series)"

    REGRESSOR_COLS: tuple[str, ...] = (
        "fcst_temp",
        "fcst_hum",
        "fcst_windspeed",
        "fcst_is_precip",
    )

    def __init__(
        self,
        history_days: int | None = 365,
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        fourier_order_daily: int = 8,
    ) -> None:
        self.history_days = history_days
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.fourier_order_daily = fourier_order_daily
        self._model = None
        self._fit_seconds: float = 0.0
        self.last_components_: pd.DataFrame | None = None

    def _prepare_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "ds": pd.to_datetime(df["timestamp"]),
                "is_workday": (df["workingday"] == 1).astype(bool),
                "is_non_workday": (df["workingday"] == 0).astype(bool),
            }
        )
        for col in self.REGRESSOR_COLS:
            out[col] = df[col].astype(float).values
        if "cnt" in df.columns:
            out["y"] = df["cnt"].astype(float).values
        return out

    def fit(self, train_df: pd.DataFrame) -> None:
        """Fit Prophet strictly on pre-evaluation history with conditional daily profiles."""
        from prophet import Prophet

        t0 = time.perf_counter()
        fit_src = train_df.sort_values("timestamp").copy()
        if self.history_days is not None:
            max_day = int(fit_src["day_index"].max())
            fit_src = fit_src[fit_src["day_index"] > max_day - self.history_days]

        holiday_dates = (
            fit_src.loc[fit_src["holiday"] == 1, "dteday"].drop_duplicates().sort_values()
        )
        # Include known calendar holidays across full dataset range so test holidays are registered
        holidays_df = pd.DataFrame(
            {
                "holiday": "public_holiday",
                "ds": pd.to_datetime(holiday_dates),
                "lower_window": 0,
                "upper_window": 0,
            }
        )

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            holidays=holidays_df if len(holidays_df) > 0 else None,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            interval_width=0.80,
        )
        model.add_seasonality(
            name="daily_workday",
            period=1,
            fourier_order=self.fourier_order_daily,
            condition_name="is_workday",
        )
        model.add_seasonality(
            name="daily_non_workday",
            period=1,
            fourier_order=self.fourier_order_daily,
            condition_name="is_non_workday",
        )
        for reg in self.REGRESSOR_COLS:
            model.add_regressor(reg)

        prophet_df = self._prepare_frame(fit_src)
        model.fit(prophet_df)
        self._model = model
        self._fit_seconds = time.perf_counter() - t0

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        target_dates: list[str],
    ) -> ForecastPrediction:
        """Predict target dates using pre-split fit + known test-day holidays & forecast weather."""
        if self._model is None:
            raise RuntimeError("ProphetForecaster must be fitted before calling predict_rolling.")

        # Register any calendar holiday dates appearing in target_dates that occurred after training cutoff
        # Prophet reads model.holidays directly during predict()
        t0 = time.perf_counter()
        target_sub = full_df[full_df["dteday"].isin(target_dates)].sort_values("timestamp").copy()

        target_holidays = (
            target_sub.loc[target_sub["holiday"] == 1, "dteday"].drop_duplicates().tolist()
        )
        if target_holidays:
            extra_hol = pd.DataFrame(
                {
                    "holiday": "public_holiday",
                    "ds": pd.to_datetime(target_holidays),
                    "lower_window": 0,
                    "upper_window": 0,
                }
            )
            if self._model.holidays is None:
                self._model.holidays = extra_hol
            else:
                existing_ds = set(pd.to_datetime(self._model.holidays["ds"]))
                new_rows = extra_hol[~extra_hol["ds"].isin(existing_ds)]
                if len(new_rows) > 0:
                    self._model.holidays = pd.concat(
                        [self._model.holidays, new_rows], ignore_index=True
                    )

        future_df = self._prepare_frame(target_sub)
        fcst = self._model.predict(future_df)

        # Save additive components aligned to target_sub for faithful Prophet explanation
        comp = fcst.copy()
        comp["dteday"] = target_sub["dteday"].values
        comp["hr"] = target_sub["hr"].astype(int).values
        self.last_components_ = comp

        out = pd.DataFrame(
            {
                "dteday": target_sub["dteday"].values,
                "hr": target_sub["hr"].astype(int).values,
                "timestamp": target_sub["timestamp"].values,
                "y_pred": np.clip(fcst["yhat"].to_numpy(dtype=float), 0.0, None),
                "y_low": np.clip(fcst["yhat_lower"].to_numpy(dtype=float), 0.0, None),
                "y_high": np.clip(fcst["yhat_upper"].to_numpy(dtype=float), 0.0, None),
            }
        )
        elapsed = time.perf_counter() - t0
        return ForecastPrediction(
            df=out.sort_values(["dteday", "hr"]).reset_index(drop=True),
            model_name=self.name,
            fit_seconds=self._fit_seconds,
            predict_seconds=elapsed,
        )
