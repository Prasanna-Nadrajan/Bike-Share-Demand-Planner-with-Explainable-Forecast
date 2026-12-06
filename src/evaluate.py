"""Evaluation metrics, rolling 28-day benchmarking, and weather-regime ablation."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.models.base import BaseForecaster, ForecastPrediction


def compute_forecast_metrics(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    observed_only: bool = True,
) -> dict[str, float]:
    """Compute hourly MAE, RMSE, Top-3 peak-hour MAE, and daily total MAE."""
    t_sub = truth_df[truth_df["is_observed"]] if observed_only else truth_df
    merged = t_sub[["dteday", "hr", "cnt"]].merge(
        pred_df[["dteday", "hr", "y_pred", "y_low", "y_high"]],
        on=["dteday", "hr"],
        how="inner",
    )

    mae = float(mean_absolute_error(merged["cnt"], merged["y_pred"]))
    rmse = float(root_mean_squared_error(merged["cnt"], merged["y_pred"]))

    # Top-3 actual peak hours per day
    peak_rows = (
        merged.sort_values(["dteday", "cnt"], ascending=[True, False]).groupby("dteday").head(3)
    )
    peak_mae = float(mean_absolute_error(peak_rows["cnt"], peak_rows["y_pred"]))

    daily = merged.groupby("dteday", as_index=False).agg(
        actual=("cnt", "sum"), pred=("y_pred", "sum")
    )
    daily_mae = float(mean_absolute_error(daily["actual"], daily["pred"]))

    coverage = float(
        ((merged["cnt"] >= merged["y_low"]) & (merged["cnt"] <= merged["y_high"])).mean() * 100.0
    )

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "peak_mae": round(peak_mae, 2),
        "daily_mae": round(daily_mae, 1),
        "interval_80_coverage_pct": round(coverage, 1),
    }


def evaluate_models_on_test(
    models: list[BaseForecaster],
    train_df: pd.DataFrame,
    full_df: pd.DataFrame,
    test_dates: list[str],
) -> tuple[pd.DataFrame, dict[str, ForecastPrediction]]:
    """Fit each model strictly on train_df (< TEST_START_DATE) and evaluate rolling 24h test predictions."""
    test_truth = full_df[full_df["dteday"].isin(test_dates)].copy()
    summary_rows: list[dict[str, Any]] = []
    predictions: dict[str, ForecastPrediction] = {}

    for model in models:
        model.fit(train_df)
        fcst = model.predict_rolling(full_df, test_dates)
        metrics = compute_forecast_metrics(test_truth, fcst.df, observed_only=True)
        predictions[model.name] = fcst
        summary_rows.append(
            {
                "model_id": model.name,
                "model_name": model.display_name,
                "fit_seconds": round(fcst.fit_seconds, 2),
                "predict_seconds": round(fcst.predict_seconds, 2),
                "total_seconds": round(fcst.fit_seconds + fcst.predict_seconds, 2),
                **metrics,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("mae").reset_index(drop=True)
    return summary_df, predictions


def compute_regime_comparison(
    test_df: pd.DataFrame,
    predictions: dict[str, ForecastPrediction],
    model_labels: dict[str, str],
) -> pd.DataFrame:
    """Compare model accuracy separately on Normal days vs Unusual (Holiday/Wet) days."""
    daily_flags = test_df.groupby("dteday", as_index=False).agg(
        holiday=("holiday", "max"),
        hol_before=("is_day_before_holiday", "max"),
        hol_after=("is_day_after_holiday", "max"),
        obs_precip_hrs=("weathersit", lambda s: int((s >= 3).sum())),
    )
    unusual_dates = set(
        daily_flags.loc[
            (daily_flags["holiday"] == 1)
            | (daily_flags["hol_before"] == 1)
            | (daily_flags["hol_after"] == 1)
            | (daily_flags["obs_precip_hrs"] >= 3),
            "dteday",
        ]
    )

    rows: list[dict[str, Any]] = []
    for m_id, fcst in predictions.items():
        for regime_name, is_unusual in (
            ("Normal Days", False),
            ("Unusual Days (Holidays / Rain)", True),
        ):
            sub_truth = test_df[
                test_df["dteday"].isin(unusual_dates)
                if is_unusual
                else ~test_df["dteday"].isin(unusual_dates)
            ]
            mets = compute_forecast_metrics(sub_truth, fcst.df, observed_only=True)
            rows.append(
                {
                    "model_id": m_id,
                    "model_name": model_labels.get(m_id, m_id),
                    "day_regime": regime_name,
                    "n_days": int(sub_truth["dteday"].nunique()),
                    "mae": mets["mae"],
                    "rmse": mets["rmse"],
                    "daily_mae": mets["daily_mae"],
                }
            )
    return pd.DataFrame(rows)
