"""Forecast uncertainty quantification, out-of-distribution rarity checks, and confidence flags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import HUM_SCALE_PCT, TEMP_SCALE_C, WINDSPEED_SCALE_KMH


@dataclass
class UncertaintyAssessment:
    """Plain-language uncertainty summary for a single forecast day."""

    level: str  # "High", "Moderate", or "Low"
    risk_score: int
    day_low: float
    day_high: float
    reasons: list[str]
    summary_sentence: str


def calibrate_conformal_margin(
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
    coverage: float = 0.80,
) -> float:
    """Compute normalized non-negative split-conformal spread multiplier on validation residuals.

    Scales each hour's [q10, q90] half-width proportionally rather than adding a constant
    offset to quiet 3 AM hours.
    """
    spread = np.maximum(y_high - y_low, 10.0)
    scores = np.maximum(y_low - y_true, y_true - y_high) / spread
    n = len(scores)
    if n == 0:
        return 0.0
    q_level = min(1.0, np.ceil((n + 1) * coverage) / n)
    multiplier = float(np.quantile(scores, q_level))
    return max(0.0, multiplier)


def compute_training_regime_stats(train_df: pd.DataFrame) -> dict[str, object]:
    """Compute strictly pre-test reference baselines and rarity thresholds."""
    daily = (
        train_df.groupby("dteday", as_index=False)
        .agg(
            day_total=("cnt", "sum"),
            holiday=("holiday", "max"),
            workingday=("workingday", "max"),
            weekday=("weekday", "first"),
            mnth=("mnth", "first"),
            mean_temp=("temp", "mean"),
            max_wind=("windspeed", "max"),
            precip_hours=("weathersit", lambda s: int((s >= 3).sum())),
        )
        .sort_values("dteday")
    )

    n_days = max(len(daily), 1)
    n_holidays = int((daily["holiday"] == 1).sum())
    precip_hr_frac = float((train_df["weathersit"] >= 3).mean())
    wind_p95 = float(train_df["windspeed"].quantile(0.95))
    temp_p05_by_month = daily.groupby("mnth")["mean_temp"].quantile(0.05).to_dict()
    temp_p95_by_month = daily.groupby("mnth")["mean_temp"].quantile(0.95).to_dict()

    # Comparable-day typical baselines anchored on recent 2012 training year if available
    recent = train_df[train_df["yr"] == 1] if (train_df["yr"] == 1).any() else train_df
    recent_daily = recent.groupby("dteday", as_index=False).agg(
        day_total=("cnt", "sum"),
        weekday=("weekday", "first"),
        workingday=("workingday", "first"),
        holiday=("holiday", "max"),
    )
    # Comparable regular days (non-holiday) by weekday and by workingday
    reg_daily = recent_daily[recent_daily["holiday"] == 0]
    typical_total_by_weekday = reg_daily.groupby("weekday")["day_total"].median().to_dict()
    typical_total_by_workday = reg_daily.groupby("workingday")["day_total"].median().to_dict()

    reg_hourly = recent[recent["holiday"] == 0]
    typical_hr_by_weekday = reg_hourly.groupby(["weekday", "hr"])["cnt"].median().to_dict()

    return {
        "n_train_days": n_days,
        "n_holidays": n_holidays,
        "holiday_pct": 100.0 * n_holidays / n_days,
        "precip_hr_pct": 100.0 * precip_hr_frac,
        "wind_p95": wind_p95,
        "temp_p05_by_month": {int(k): float(v) for k, v in temp_p05_by_month.items()},
        "temp_p95_by_month": {int(k): float(v) for k, v in temp_p95_by_month.items()},
        "typical_total_by_weekday": {int(k): float(v) for k, v in typical_total_by_weekday.items()},
        "typical_total_by_workday": {int(k): float(v) for k, v in typical_total_by_workday.items()},
        "typical_hr_by_weekday": {
            f"{int(k[0])}_{int(k[1])}": float(v) for k, v in typical_hr_by_weekday.items()
        },
        "global_median_daily_total": float(recent_daily["day_total"].median()),
    }


def assess_day_uncertainty(
    day_df: pd.DataFrame,
    day_pred_df: pd.DataFrame,
    train_stats: dict[str, object],
    model_name: str,
) -> UncertaintyAssessment:
    """Assess forecast reliability strictly from forecast-time inputs and training rarity."""
    row0 = day_df.sort_values("hr").iloc[0]
    pred_total = float(day_pred_df["y_pred"].sum())
    day_low = float(day_pred_df["y_low"].sum())
    day_high = float(day_pred_df["y_high"].sum())

    reasons: list[str] = []
    risk = 0

    is_holiday = int(row0["holiday"]) == 1
    is_hol_adj = (
        int(row0.get("is_day_before_holiday", 0)) == 1
        or int(row0.get("is_day_after_holiday", 0)) == 1
    )
    mnth = int(row0["mnth"])
    precip_hours = int((day_df["fcst_weathersit"] >= 3).sum())
    severe_hours = int((day_df["fcst_weathersit"] >= 4).sum())
    mean_fcst_temp = float(day_df["fcst_temp"].mean())
    max_fcst_wind = float(day_df["fcst_windspeed"].max())
    mean_fcst_hum = float(day_df["fcst_hum"].mean())

    # 1. Public holiday sparsity
    if is_holiday:
        n_hol = int(train_stats["n_holidays"])
        hol_pct = float(train_stats["holiday_pct"])
        reasons.append(
            f"Official public holiday — the historical record contains only {n_hol} holidays "
            f"({hol_pct:.1f}% of days), and winter holidays experience much sharper ridership drops "
            f"than warm-weather holidays."
        )
        risk += 2

    # 2. Holiday-adjacent bridge day
    if is_hol_adj and not is_holiday:
        reasons.append(
            "Day adjacent to a public holiday — commuter demand often drops sharply even when "
            "scheduled as a standard workday."
        )
        risk += 1

    # 3. Forecasted precipitation / storm
    if severe_hours > 0:
        reasons.append(
            "Severe storm or freezing precipitation is forecasted — extreme weather appeared in "
            "fewer than 0.1% of historical hours."
        )
        risk += 2
    elif precip_hours >= 3:
        pct = float(train_stats["precip_hr_pct"])
        reasons.append(
            f"Extended rain or snow is forecasted ({precip_hours} hours of precipitation; "
            f"occurred in only {pct:.1f}% of historical hours), making rider turnout harder to pin down."
        )
        risk += 2 if precip_hours >= 8 else 1

    # 4. Unusual temperature or high wind for the season
    temp_p05 = float(train_stats["temp_p05_by_month"].get(mnth, 0.15))
    wind_p95 = float(train_stats["wind_p95"])
    mean_fcst_wind = float(day_df["fcst_windspeed"].mean())
    if mean_fcst_temp < temp_p05:
        reasons.append(
            f"Unusually cold forecast for this time of year (daily average around "
            f"{mean_fcst_temp * TEMP_SCALE_C:.0f}°C), near the coldest 5% of historical days."
        )
        risk += 1
    if mean_fcst_wind > wind_p95 or max_fcst_wind >= 0.52:
        reasons.append(
            f"Strong gusts forecasted (up to {max_fcst_wind * WINDSPEED_SCALE_KMH:.0f} km/h, "
            f"windiest historical tier)."
        )
        risk += 1
    if mean_fcst_hum * HUM_SCALE_PCT >= 88.0 and precip_hours < 3:
        reasons.append(
            f"Very damp air forecasted ({mean_fcst_hum * HUM_SCALE_PCT:.0f}% average humidity), "
            f"which increases sensitivity to sudden drizzle."
        )

    # 5. Recent ridership regime shock (yesterday vs typical)
    prev_day_total = float(row0.get("prev_day_total", pred_total))
    prev_weekday = (int(row0["weekday"]) - 1) % 7
    typ_prev = float(
        train_stats["typical_total_by_weekday"].get(
            prev_weekday, train_stats["global_median_daily_total"]
        )
    )
    if typ_prev > 0 and prev_day_total < 0.55 * typ_prev:
        drop_pct = 100.0 * (1.0 - prev_day_total / typ_prev)
        reasons.append(
            f"Yesterday's observed ridership was {drop_pct:.0f}% below typical levels for that "
            f"weekday, signaling an ongoing disruption or holiday slowdown."
        )
        risk += 1

    # 6. Wide prediction band or model blind spots
    rel_width = (day_high - day_low) / max(pred_total, 200.0)
    if rel_width > 1.05:
        reasons.append(
            f"Wide uncertainty range ({day_low:,.0f} to {day_high:,.0f} daily rentals) reflects "
            f"higher hour-to-hour volatility."
        )
        risk += 1

    temp_swing_c = abs(float(day_df["fcst_temp_delta_vs_yday"].mean())) * TEMP_SCALE_C
    if model_name == "baseline" and (
        is_holiday or is_hol_adj or precip_hours >= 3 or temp_swing_c >= 5.0
    ):
        reasons.append(
            "Model blind spot: the repeat-last-week rule ignores tomorrow's holiday status and "
            "weather changes."
        )
        risk += 2
    elif model_name == "chronos_bolt" and (is_holiday or precip_hours >= 3):
        reasons.append(
            "Model blind spot: this univariate time-series model does not observe tomorrow's "
            "weather forecast or holiday flag."
        )
        risk += 2

    if risk >= 2:
        level = "Low"
        summary = (
            f"Lower forecast reliability ({day_low:,.0f}–{day_high:,.0f} expected range): "
            + " ".join(reasons[:2])
        )
    elif risk == 1:
        level = "Moderate"
        summary = (
            f"Moderate forecast reliability ({day_low:,.0f}–{day_high:,.0f} expected range): "
            + " ".join(reasons[:2])
        )
    else:
        level = "High"
        reasons.append(
            "Standard seasonal weather and normal workweek/weekend schedule well-represented in history."
        )
        summary = (
            f"High forecast reliability ({day_low:,.0f}–{day_high:,.0f} expected range): "
            f"conditions match common patterns in the two-year historical log."
        )

    return UncertaintyAssessment(
        level=level,
        risk_score=risk,
        day_low=day_low,
        day_high=day_high,
        reasons=reasons,
        summary_sentence=summary,
    )
