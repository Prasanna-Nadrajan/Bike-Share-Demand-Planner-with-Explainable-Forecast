"""Strictly causal feature engineering anchored at forecast origin D-1 23:00."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Semantic concept grouping for plain-language operator explanations
FEATURE_CONCEPT_MAP: dict[str, tuple[str, str]] = {
    # Time of day & commute rhythm
    "hr": ("time_of_day", "Time-of-day commute rhythm"),
    "hr_sin": ("time_of_day", "Time-of-day commute rhythm"),
    "hr_cos": ("time_of_day", "Time-of-day commute rhythm"),
    # Workweek vs weekend schedule
    "weekday": ("day_type", "Day-of-week schedule (workday vs. weekend)"),
    "workingday": ("day_type", "Day-of-week schedule (workday vs. weekend)"),
    "is_weekend": ("day_type", "Day-of-week schedule (workday vs. weekend)"),
    # Holiday & holiday-adjacent schedule
    "holiday": ("holiday_schedule", "Public holiday & holiday-week schedule"),
    "is_day_before_holiday": ("holiday_schedule", "Public holiday & holiday-week schedule"),
    "is_day_after_holiday": ("holiday_schedule", "Public holiday & holiday-week schedule"),
    # Forecasted temperature & comfort
    "fcst_temp": ("temperature", "Forecasted temperature & comfort"),
    "fcst_feels_like": ("temperature", "Forecasted temperature & comfort"),
    "fcst_temp_delta_vs_yday": ("temperature", "Forecasted temperature & comfort"),
    "yday_mean_temp": ("temperature", "Forecasted temperature & comfort"),
    # Forecasted precipitation, sky & humidity
    "fcst_weathersit": ("precipitation_sky", "Forecasted sky conditions & precipitation"),
    "fcst_is_precip": ("precipitation_sky", "Forecasted sky conditions & precipitation"),
    "fcst_hum": ("precipitation_sky", "Forecasted sky conditions & precipitation"),
    "yday_precip_hours": ("precipitation_sky", "Forecasted sky conditions & precipitation"),
    # Forecasted wind
    "fcst_windspeed": ("wind", "Forecasted wind conditions"),
    # Recent ridership momentum & origin state
    "lag_24": ("recent_demand", "Recent ridership momentum"),
    "lag_48": ("recent_demand", "Recent ridership momentum"),
    "lag_72": ("recent_demand", "Recent ridership momentum"),
    "lag_168": ("recent_demand", "Recent ridership momentum"),
    "lag_336": ("recent_demand", "Recent ridership momentum"),
    "last_obs_23h": ("recent_demand", "Recent ridership momentum"),
    "prev_day_total": ("recent_demand", "Recent ridership momentum"),
    "prev_day_peak": ("recent_demand", "Recent ridership momentum"),
    "prev_day_evening_mean": ("recent_demand", "Recent ridership momentum"),
    "same_hr_mean_7d": ("recent_demand", "Recent ridership momentum"),
    "same_hr_mean_28d": ("recent_demand", "Recent ridership momentum"),
    "same_hr_same_worktype_4w": ("recent_demand", "Recent ridership momentum"),
    "rolling_7d_overall_mean": ("recent_demand", "Recent ridership momentum"),
    "trend_ratio_7d_28d": ("recent_demand", "Recent ridership momentum"),
    "prev_day_casual_share": ("recent_demand", "Recent ridership momentum"),
    # Seasonal & multi-year baseline growth
    "mnth": ("seasonal_trend", "Seasonal calendar & year-over-year ridership trend"),
    "doy_sin": ("seasonal_trend", "Seasonal calendar & year-over-year ridership trend"),
    "doy_cos": ("seasonal_trend", "Seasonal calendar & year-over-year ridership trend"),
    "yr": ("seasonal_trend", "Seasonal calendar & year-over-year ridership trend"),
    "day_index": ("seasonal_trend", "Seasonal calendar & year-over-year ridership trend"),
    "rolling_28d_overall_mean": (
        "seasonal_trend",
        "Seasonal calendar & year-over-year ridership trend",
    ),
}

FEATURE_SETS: dict[str, list[str]] = {
    "calendar_weather": [
        "hr",
        "hr_sin",
        "hr_cos",
        "weekday",
        "workingday",
        "is_weekend",
        "holiday",
        "is_day_before_holiday",
        "is_day_after_holiday",
        "mnth",
        "doy_sin",
        "doy_cos",
        "yr",
        "day_index",
        "fcst_temp",
        "fcst_feels_like",
        "fcst_hum",
        "fcst_windspeed",
        "fcst_weathersit",
        "fcst_is_precip",
    ],
    "basic_lags": [
        "hr",
        "hr_sin",
        "hr_cos",
        "weekday",
        "workingday",
        "is_weekend",
        "holiday",
        "is_day_before_holiday",
        "is_day_after_holiday",
        "mnth",
        "doy_sin",
        "doy_cos",
        "yr",
        "day_index",
        "fcst_temp",
        "fcst_feels_like",
        "fcst_hum",
        "fcst_windspeed",
        "fcst_weathersit",
        "fcst_is_precip",
        "lag_24",
        "lag_168",
    ],
    "full_causal": list(FEATURE_CONCEPT_MAP.keys()),
}

ALL_FEATURE_COLUMNS = FEATURE_SETS["full_causal"]


def build_feature_matrix(df_with_weather: pd.DataFrame) -> pd.DataFrame:
    """Build strictly causal features per (dteday=D, hr=h) from forecast origin D-1 23:00.

    Requires weather columns (`fcst_*`) to already be attached via `build_weather_regime`.
    All historical lags and rolling averages strictly reference timestamps <= D-1 23:00.
    """
    df = df_with_weather.sort_values("timestamp").reset_index(drop=True).copy()

    # 1. Known calendar & schedule features for day D
    df["hr_sin"] = np.sin(2.0 * np.pi * df["hr"] / 24.0)
    df["hr_cos"] = np.cos(2.0 * np.pi * df["hr"] / 24.0)
    df["is_weekend"] = df["weekday"].isin([0, 6]).astype(int)

    doy = df["date"].dt.dayofyear.astype(float)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 366.0)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 366.0)

    # Known public-holiday adjacency (derived strictly from calendar holiday schedule)
    daily_cal = (
        df[["dteday", "holiday"]]
        .drop_duplicates("dteday")
        .sort_values("dteday")
        .reset_index(drop=True)
    )
    daily_cal["is_day_before_holiday"] = daily_cal["holiday"].shift(-1, fill_value=0).astype(int)
    daily_cal["is_day_after_holiday"] = daily_cal["holiday"].shift(1, fill_value=0).astype(int)
    df = df.merge(
        daily_cal[["dteday", "is_day_before_holiday", "is_day_after_holiday"]],
        on="dteday",
        how="left",
    )

    # 2. Strictly origin-safe hourly lags (every lag >= 24h)
    df["lag_24"] = df["cnt"].shift(24)
    df["lag_48"] = df["cnt"].shift(48)
    df["lag_72"] = df["cnt"].shift(72)
    df["lag_168"] = df["cnt"].shift(168)
    df["lag_336"] = df["cnt"].shift(336)

    # Same-hour rolling averages strictly prior to day D
    hr_grp = df.groupby("hr")["cnt"]
    df["same_hr_mean_7d"] = hr_grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    df["same_hr_mean_28d"] = hr_grp.transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).mean()
    )
    df["same_hr_same_worktype_4w"] = df.groupby(["hr", "workingday"])["cnt"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).mean()
    )

    # 3. Daily summaries strictly anchored at D-1 (shifted +1 day)
    daily_obs = (
        df.groupby("dteday", as_index=False)
        .agg(
            day_total=("cnt", "sum"),
            day_peak=("cnt", "max"),
            day_casual=("casual", "sum"),
            day_mean_temp=("temp", "mean"),
            day_precip_hours=("weathersit", lambda s: int((s >= 3).sum())),
        )
        .sort_values("dteday")
        .reset_index(drop=True)
    )
    hr23 = df[df["hr"] == 23][["dteday", "cnt"]].rename(columns={"cnt": "day_23h"})
    eve = (
        df[df["hr"].between(17, 22)]
        .groupby("dteday", as_index=False)["cnt"]
        .mean()
        .rename(columns={"cnt": "day_evening_mean"})
    )
    daily_obs = daily_obs.merge(hr23, on="dteday", how="left").merge(eve, on="dteday", how="left")
    daily_obs["day_casual_share"] = daily_obs["day_casual"] / daily_obs["day_total"].clip(lower=1.0)

    # Shift daily statistics forward 1 day so day D only observes D-1 and earlier
    shifted_daily = pd.DataFrame({"dteday": daily_obs["dteday"]})
    shifted_daily["last_obs_23h"] = daily_obs["day_23h"].shift(1)
    shifted_daily["prev_day_total"] = daily_obs["day_total"].shift(1)
    shifted_daily["prev_day_peak"] = daily_obs["day_peak"].shift(1)
    shifted_daily["prev_day_evening_mean"] = daily_obs["day_evening_mean"].shift(1)
    shifted_daily["prev_day_casual_share"] = daily_obs["day_casual_share"].shift(1)
    shifted_daily["yday_mean_temp"] = daily_obs["day_mean_temp"].shift(1)
    shifted_daily["yday_precip_hours"] = daily_obs["day_precip_hours"].shift(1)

    shifted_daily["rolling_7d_overall_mean"] = (
        daily_obs["day_total"].shift(1).rolling(7, min_periods=1).mean() / 24.0
    )
    shifted_daily["rolling_28d_overall_mean"] = (
        daily_obs["day_total"].shift(1).rolling(28, min_periods=1).mean() / 24.0
    )
    shifted_daily["trend_ratio_7d_28d"] = shifted_daily["rolling_7d_overall_mean"] / shifted_daily[
        "rolling_28d_overall_mean"
    ].clip(lower=1.0)

    df = df.merge(shifted_daily, on="dteday", how="left")

    # 4. Temperature shift relative to yesterday's observed same hour
    yday_obs_temp = df["temp"].shift(24)
    df["fcst_temp_delta_vs_yday"] = df["fcst_temp"] - yday_obs_temp

    # Backfill earliest Jan 2011 warmup rows (never used in test or CV evaluation)
    warmup_fill_cols = [
        "lag_24",
        "lag_48",
        "lag_72",
        "lag_168",
        "lag_336",
        "last_obs_23h",
        "prev_day_total",
        "prev_day_peak",
        "prev_day_evening_mean",
        "prev_day_casual_share",
        "yday_mean_temp",
        "yday_precip_hours",
        "same_hr_mean_7d",
        "same_hr_mean_28d",
        "same_hr_same_worktype_4w",
        "rolling_7d_overall_mean",
        "rolling_28d_overall_mean",
        "trend_ratio_7d_28d",
        "fcst_temp_delta_vs_yday",
    ]
    for col in warmup_fill_cols:
        df[col] = df[col].bfill()

    return df
