"""Single-row manual feature inference and batch Excel (.xlsx) prediction utilities."""

from __future__ import annotations

import datetime as dt
import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import (
    ARTIFACTS_DIR,
    HUM_SCALE_PCT,
    TEMP_SCALE_C,
    WEATHER_LABELS,
    WEEKDAY_NAMES,
    WINDSPEED_SCALE_KMH,
    format_hour_label,
)
from src.explainability import (
    ComparableReferenceBuilder,
    ConceptContribution,
    _concept_label,
    _describe_concept,
    _sort_drivers_for_direction,
    assert_no_technical_jargon,
)
from src.features import ALL_FEATURE_COLUMNS
from src.models.feature_gbdt import LightGBMForecaster
from src.weather_forecast import compute_apparent_temperature_norm

TARGET_AND_LEAKY_INPUT_COLUMNS: tuple[str, ...] = (
    "cnt",
    "actual_cnt",
    "actual_rentals",
    "actual",
    "casual",
    "registered",
    "atemp",
    "instant",
)

CORE_OPERATOR_COLUMNS: tuple[str, ...] = (
    "dteday",
    "hr",
    "workingday",
    "holiday",
    "temp_c",
    "hum_pct",
    "windspeed_kmh",
    "weathersit",
    "lag_24",
    "lag_168",
    "prev_day_total",
)

WEATHER_TEXT_MAP: dict[str, int] = {
    "clear": 1,
    "clear or partly cloudy": 1,
    "partly cloudy": 1,
    "sunny": 1,
    "cloudy": 2,
    "cloudy or misty": 2,
    "cloudy/misty": 2,
    "mist": 2,
    "misty": 2,
    "light rain": 3,
    "light rain or snow": 3,
    "light rain/snow": 3,
    "rain": 3,
    "snow": 3,
    "light snow": 3,
    "storm": 4,
    "severe storm": 4,
    "heavy storm": 4,
    "heavy rain": 4,
    "heavy storm or freezing precipitation": 4,
}


@dataclass
class SinglePredictionResult:
    """Prediction, range, and model-faithful drivers for one manually specified hour."""

    y_pred: float
    y_low: float
    y_high: float
    comparable_typical: float
    delta_vs_comparable: float
    hour_label: str
    weekday_name: str
    confidence_level: str
    confidence_note: str
    drivers: list[ConceptContribution]
    derived_fields: list[str]
    imputed_fields: list[str]
    resolved_features: dict[str, float]


@dataclass
class BatchExcelResult:
    """Processed DataFrame, Excel output bytes, audit metadata, and optional evaluation."""

    result_df: pd.DataFrame
    output_excel_bytes: bytes
    sheet_name: str
    available_sheets: list[str]
    row_count: int
    total_predicted: float
    mean_predicted: float
    min_predicted: float
    max_predicted: float
    peak_row_summary: str
    detected_schema: str
    weather_unit_used: str
    derived_fields: list[str]
    imputed_fields: list[str]
    warnings: list[str]
    eval_metrics: dict[str, float] | None


def _safe_float(val: Any, default: float) -> float:
    if val is None:
        return default
    try:
        num = float(val)
        return default if np.isnan(num) or np.isinf(num) else num
    except (TypeError, ValueError):
        return default


def default_feature_context(
    train_stats: dict[str, Any],
    dteday: dt.date,
    hr: int,
    holiday: int = 0,
    workingday: int | None = None,
    fcst_temp_c: float = 12.0,
    fcst_hum_pct: float = 65.0,
    fcst_wind_kmh: float = 12.0,
    fcst_weathersit: int = 1,
) -> dict[str, float]:
    """Build a complete leak-free 39-feature default dictionary anchored on training stats."""
    uci_wd = (dteday.weekday() + 1) % 7
    is_wknd = 1 if uci_wd in (0, 6) else 0
    hol = 1 if int(holiday) == 1 else 0
    wkday = (0 if (is_wknd == 1 or hol == 1) else 1) if workingday is None else int(workingday)

    typ_hr_map: dict[str, float] = train_stats.get("typical_hr_by_weekday", {})
    typ_tot_map: dict[int | str, float] = train_stats.get("typical_total_by_weekday", {})
    global_tot = float(train_stats.get("global_median_daily_total", 6136.5))

    def _get_typ_total(wd_idx: int) -> float:
        if wd_idx in typ_tot_map:
            return float(typ_tot_map[wd_idx])
        return float(typ_tot_map.get(str(wd_idx), global_tot))

    hr_typ = float(typ_hr_map.get(f"{uci_wd}_{hr}", global_tot / 24.0))
    prev_wd = (uci_wd - 1) % 7
    yday_hr_typ = float(typ_hr_map.get(f"{prev_wd}_{hr}", hr_typ))
    yday_tot_typ = _get_typ_total(prev_wd)
    yday_23h = float(typ_hr_map.get(f"{prev_wd}_23", 102.0))
    yday_evening = float(
        np.mean([float(typ_hr_map.get(f"{prev_wd}_{h}", 320.0)) for h in range(17, 23)])
    )
    yday_peak = float(max(float(typ_hr_map.get(f"{prev_wd}_{h}", 550.0)) for h in range(24)))

    # 7-day rolling same-hour mean matching typical weekday distribution
    same_hr_7d = float(np.mean([float(typ_hr_map.get(f"{w}_{hr}", hr_typ)) for w in range(7)]))

    t_norm = float(np.clip(fcst_temp_c / TEMP_SCALE_C, 0.0, 1.0))
    h_norm = float(np.clip(fcst_hum_pct / HUM_SCALE_PCT, 0.0, 1.0))
    w_norm = float(np.clip(fcst_wind_kmh / WINDSPEED_SCALE_KMH, 0.0, 1.0))
    feels = float(
        compute_apparent_temperature_norm(
            pd.Series([t_norm]), pd.Series([h_norm]), pd.Series([w_norm])
        ).iloc[0]
    )

    doy = dteday.timetuple().tm_yday
    yr = 0.0 if dteday.year <= 2011 else 1.0
    day_index = float(max(0, min(800, (dteday - dt.date(2011, 1, 1)).days)))
    r7_mean = yday_tot_typ / 24.0
    r28_mean = global_tot / 24.0

    return {
        "hr": float(hr),
        "hr_sin": float(np.sin(2.0 * np.pi * hr / 24.0)),
        "hr_cos": float(np.cos(2.0 * np.pi * hr / 24.0)),
        "weekday": float(uci_wd),
        "workingday": float(wkday),
        "is_weekend": float(is_wknd),
        "holiday": float(hol),
        "is_day_before_holiday": 0.0,
        "is_day_after_holiday": 0.0,
        "mnth": float(dteday.month),
        "doy_sin": float(np.sin(2.0 * np.pi * doy / 366.0)),
        "doy_cos": float(np.cos(2.0 * np.pi * doy / 366.0)),
        "yr": yr,
        "day_index": day_index,
        "fcst_temp": t_norm,
        "fcst_feels_like": feels,
        "fcst_hum": h_norm,
        "fcst_windspeed": w_norm,
        "fcst_weathersit": float(int(np.clip(fcst_weathersit, 1, 4))),
        "fcst_is_precip": float(1 if int(fcst_weathersit) >= 3 else 0),
        "fcst_temp_delta_vs_yday": 0.0,
        "lag_24": yday_hr_typ,
        "lag_48": float(typ_hr_map.get(f"{(uci_wd - 2) % 7}_{hr}", hr_typ)),
        "lag_72": float(typ_hr_map.get(f"{(uci_wd - 3) % 7}_{hr}", hr_typ)),
        "lag_168": hr_typ,
        "lag_336": hr_typ,
        "last_obs_23h": yday_23h,
        "prev_day_total": yday_tot_typ,
        "prev_day_peak": yday_peak,
        "prev_day_evening_mean": yday_evening,
        "same_hr_mean_7d": same_hr_7d,
        "same_hr_mean_28d": same_hr_7d,
        "same_hr_same_worktype_4w": hr_typ,
        "rolling_7d_overall_mean": r7_mean,
        "rolling_28d_overall_mean": r28_mean,
        "trend_ratio_7d_28d": r7_mean / max(r28_mean, 1.0),
        "prev_day_casual_share": 0.14 if is_wknd == 0 else 0.24,
        "yday_mean_temp": t_norm,
        "yday_precip_hours": 0.0,
    }


def _find_col(col_map: dict[str, str], *candidates: str) -> str | None:
    for cand in candidates:
        key = cand.strip().lower()
        if key in col_map:
            return col_map[key]
    return None


def _parse_weathersit_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return numeric.round().clip(1, 4).astype(int)

    mapped: list[int] = []
    for raw in series:
        num = pd.to_numeric(raw, errors="coerce")
        if pd.notna(num):
            mapped.append(int(np.clip(round(float(num)), 1, 4)))
        else:
            txt = str(raw).strip().lower() if pd.notna(raw) else ""
            val = WEATHER_TEXT_MAP.get(txt)
            if val is None:
                if "storm" in txt or "heavy" in txt:
                    val = 4
                elif "rain" in txt or "snow" in txt or "drizzle" in txt:
                    val = 3
                elif "cloud" in txt or "mist" in txt or "fog" in txt or "overcast" in txt:
                    val = 2
                else:
                    val = 1
            mapped.append(val)
    return pd.Series(mapped, index=series.index, dtype=int)


def prepare_model_feature_frame(
    raw_df: pd.DataFrame,
    train_stats: dict[str, Any],
    weather_unit_mode: str = "auto",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize any supported input DataFrame into the strict 39-feature LightGBM schema.

    Supports:
      1) Full 39-feature schemas (e.g., artifacts/test_features.csv exported to Excel)
      2) UCI raw hour.csv schemas (temp, hum, windspeed, weathersit in [0, 1])
      3) Operator-friendly physical schemas (temp_c, hum_pct, windspeed_kmh, weathersit)
    """
    if raw_df is None or len(raw_df) == 0:
        raise ValueError("The uploaded sheet has 0 rows of feature data.")

    df = raw_df.copy()
    # Drop completely empty rows from Excel trailing whitespace
    df = df.dropna(how="all").reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("The uploaded sheet only contains blank rows.")

    col_map = {str(c).strip().lower(): c for c in df.columns}
    derived: list[str] = []
    imputed: list[str] = []
    warnings: list[str] = []

    out = pd.DataFrame(index=df.index)

    # Extract optional timestamp / date / hour
    ts_col = _find_col(col_map, "timestamp", "datetime", "date_time")
    dt_col = _find_col(col_map, "dteday", "date", "forecast_date")
    hr_col = _find_col(col_map, "hr", "hour")

    parsed_dates: pd.Series | None = None
    if dt_col is not None and df[dt_col].notna().any():
        parsed_dates = pd.to_datetime(df[dt_col], errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError(
                f"Column '{dt_col}' contains invalid date values; use YYYY-MM-DD or Excel Date cells."
            )
    elif ts_col is not None and df[ts_col].notna().any():
        parsed_ts = pd.to_datetime(df[ts_col], errors="coerce")
        if parsed_ts.notna().any():
            parsed_dates = parsed_ts

    if hr_col is not None:
        hr_vals = pd.to_numeric(df[hr_col], errors="coerce")
        if hr_vals.isna().any():
            raise ValueError(
                f"Column '{hr_col}' contains non-numeric or missing hour values (expected 0–23)."
            )
        hr_int = hr_vals.round().astype(int)
        if ((hr_int < 0) | (hr_int > 23)).any():
            raise ValueError(f"Column '{hr_col}' must contain integer hours between 0 and 23.")
        out["hr"] = hr_int
    elif ts_col is not None:
        parsed_ts = pd.to_datetime(df[ts_col], errors="coerce")
        if parsed_ts.isna().any():
            raise ValueError(
                "Could not parse hour from 'timestamp' column and no 'hr' column exists."
            )
        out["hr"] = parsed_ts.dt.hour.astype(int)
        derived.append("hr")
    else:
        raise ValueError(
            "Missing required hour column: include 'hr' (0–23), 'hour', or 'timestamp'."
        )

    if parsed_dates is not None and not parsed_dates.isna().any():
        out["dteday"] = parsed_dates.dt.strftime("%Y-%m-%d")
        doy = parsed_dates.dt.dayofyear.astype(float)
        inferred_wd = ((parsed_dates.dt.dayofweek + 1) % 7).astype(int)
        inferred_mnth = parsed_dates.dt.month.astype(int)
        inferred_yr = np.where(parsed_dates.dt.year <= 2011, 0, 1).astype(int)
        inferred_day_idx = (
            (parsed_dates - pd.Timestamp("2011-01-01")).dt.days.clip(lower=0, upper=800).astype(int)
        )
    else:
        # Construct calendar fallback from mnth/yr/weekday columns
        out["dteday"] = [f"Row-{i + 1}" for i in range(len(df))]
        mnth_col = _find_col(col_map, "mnth", "month")
        if mnth_col is not None:
            inferred_mnth = (
                pd.to_numeric(df[mnth_col], errors="coerce")
                .fillna(12)
                .round()
                .clip(1, 12)
                .astype(int)
            )
        else:
            inferred_mnth = pd.Series(12, index=df.index, dtype=int)
            imputed.append("mnth")
        wd_col_tmp = _find_col(col_map, "weekday", "day_of_week")
        if wd_col_tmp is not None:
            inferred_wd = (
                pd.to_numeric(df[wd_col_tmp], errors="coerce")
                .fillna(3)
                .round()
                .clip(0, 6)
                .astype(int)
            )
        else:
            inferred_wd = pd.Series(3, index=df.index, dtype=int)
            imputed.append("weekday")
        yr_col_tmp = _find_col(col_map, "yr", "year")
        if yr_col_tmp is not None:
            yr_num = pd.to_numeric(df[yr_col_tmp], errors="coerce").fillna(1)
            inferred_yr = np.where(
                yr_num >= 2012, 1, np.where(yr_num == 2011, 0, yr_num.clip(0, 1))
            ).astype(int)
        else:
            inferred_yr = pd.Series(1, index=df.index, dtype=int)
        inferred_day_idx = pd.Series(710, index=df.index, dtype=int)
        approx_dates = pd.to_datetime(
            {
                "year": np.where(inferred_yr == 0, 2011, 2012),
                "month": inferred_mnth,
                "day": 15,
            }
        )
        doy = approx_dates.dt.dayofyear.astype(float)

    # Calendar columns (preserve explicit model columns when supplied)
    for col_name, src_cands, fallback, is_derived_flag in (
        ("mnth", ("mnth", "month"), inferred_mnth, True),
        ("weekday", ("weekday", "day_of_week"), inferred_wd, True),
        ("yr", ("yr", "year"), pd.Series(inferred_yr, index=df.index), True),
        ("day_index", ("day_index",), pd.Series(inferred_day_idx, index=df.index), True),
    ):
        found = _find_col(col_map, *src_cands)
        if found is not None:
            vals = pd.to_numeric(df[found], errors="coerce")
            if col_name == "yr":
                vals = np.where(vals >= 2012, 1, np.where(vals == 2011, 0, vals.clip(0, 1)))
            out[col_name] = pd.Series(vals, index=df.index).fillna(fallback).round().astype(int)
        else:
            out[col_name] = fallback
            if is_derived_flag and col_name not in imputed:
                derived.append(col_name)

    hol_col = _find_col(col_map, "holiday", "is_holiday")
    if hol_col is not None:
        out["holiday"] = (
            pd.to_numeric(df[hol_col], errors="coerce").fillna(0).round().clip(0, 1).astype(int)
        )
    else:
        out["holiday"] = 0
        imputed.append("holiday")

    wknd_col = _find_col(col_map, "is_weekend")
    if wknd_col is not None:
        out["is_weekend"] = (
            pd.to_numeric(df[wknd_col], errors="coerce").fillna(0).round().clip(0, 1).astype(int)
        )
    else:
        out["is_weekend"] = out["weekday"].isin([0, 6]).astype(int)
        derived.append("is_weekend")

    work_col = _find_col(col_map, "workingday", "is_workday")
    if work_col is not None:
        out["workingday"] = (
            pd.to_numeric(df[work_col], errors="coerce").fillna(1).round().clip(0, 1).astype(int)
        )
    else:
        out["workingday"] = ((out["is_weekend"] == 0) & (out["holiday"] == 0)).astype(int)
        derived.append("workingday")

    for adj_col in ("is_day_before_holiday", "is_day_after_holiday"):
        found = _find_col(col_map, adj_col)
        if found is not None:
            out[adj_col] = (
                pd.to_numeric(df[found], errors="coerce").fillna(0).round().clip(0, 1).astype(int)
            )
        else:
            out[adj_col] = 0
            imputed.append(adj_col)

    # Cyclical transforms
    for trig_col, calc_series in (
        ("hr_sin", np.sin(2.0 * np.pi * out["hr"] / 24.0)),
        ("hr_cos", np.cos(2.0 * np.pi * out["hr"] / 24.0)),
        ("doy_sin", np.sin(2.0 * np.pi * doy / 366.0)),
        ("doy_cos", np.cos(2.0 * np.pi * doy / 366.0)),
    ):
        found = _find_col(col_map, trig_col)
        if found is not None and pd.to_numeric(df[found], errors="coerce").notna().all():
            out[trig_col] = pd.to_numeric(df[found], errors="coerce").astype(float)
        else:
            out[trig_col] = calc_series.astype(float)
            derived.append(trig_col)

    # Weather features with explicit or auto-detected physical vs normalized scaling
    unit_notes: list[str] = []

    def _resolve_weather_var(
        target_col: str,
        phys_names: tuple[str, ...],
        norm_names: tuple[str, ...],
        scale_div: float,
        unit_label: str,
        default_norm: float,
    ) -> pd.Series:
        nonlocal imputed
        phys_col = _find_col(col_map, *phys_names)
        norm_col = _find_col(col_map, *norm_names)

        if weather_unit_mode == "physical":
            chosen = phys_col or norm_col
            if chosen is None:
                imputed.append(target_col)
                return pd.Series(default_norm, index=df.index, dtype=float)
            vals = pd.to_numeric(df[chosen], errors="coerce").fillna(default_norm * scale_div)
            unit_notes.append(f"{chosen}→physical({unit_label})")
            return (vals / scale_div).clip(0.0, 1.0).astype(float)

        if weather_unit_mode == "normalized":
            chosen = norm_col or phys_col
            if chosen is None:
                imputed.append(target_col)
                return pd.Series(default_norm, index=df.index, dtype=float)
            vals = pd.to_numeric(df[chosen], errors="coerce").fillna(default_norm)
            unit_notes.append(f"{chosen}→normalized[0–1]")
            return vals.clip(0.0, 1.0).astype(float)

        # Auto mode
        if phys_col is not None:
            vals = pd.to_numeric(df[phys_col], errors="coerce").fillna(default_norm * scale_div)
            unit_notes.append(f"{phys_col}({unit_label})")
            return (vals / scale_div).clip(0.0, 1.0).astype(float)
        if norm_col is not None:
            vals = pd.to_numeric(df[norm_col], errors="coerce").fillna(default_norm)
            max_v = float(vals.max())
            if max_v > 1.25:
                warnings.append(
                    f"Column '{norm_col}' contains values > 1.25 (max {max_v:.1f}); "
                    f"automatically converted from {unit_label} to normalized [0, 1]."
                )
                unit_notes.append(f"{norm_col}(auto {unit_label})")
                return (vals / scale_div).clip(0.0, 1.0).astype(float)
            unit_notes.append(f"{norm_col}([0–1])")
            return vals.clip(0.0, 1.0).astype(float)

        imputed.append(target_col)
        return pd.Series(default_norm, index=df.index, dtype=float)

    out["fcst_temp"] = _resolve_weather_var(
        "fcst_temp",
        ("temp_c", "temperature_c", "fcst_temp_c"),
        ("fcst_temp", "temp", "temperature"),
        TEMP_SCALE_C,
        "°C",
        0.35,
    )
    out["fcst_hum"] = _resolve_weather_var(
        "fcst_hum",
        ("hum_pct", "humidity_pct", "fcst_hum_pct"),
        ("fcst_hum", "hum", "humidity"),
        HUM_SCALE_PCT,
        "%",
        0.65,
    )
    out["fcst_windspeed"] = _resolve_weather_var(
        "fcst_windspeed",
        ("windspeed_kmh", "wind_kmh", "fcst_windspeed_kmh"),
        ("fcst_windspeed", "windspeed", "wind"),
        WINDSPEED_SCALE_KMH,
        "km/h",
        0.18,
    )

    ws_col = _find_col(col_map, "fcst_weathersit", "weathersit", "weather_condition", "sky")
    if ws_col is not None:
        out["fcst_weathersit"] = _parse_weathersit_series(df[ws_col])
    else:
        out["fcst_weathersit"] = 1
        imputed.append("fcst_weathersit")

    precip_col = _find_col(col_map, "fcst_is_precip", "is_precip")
    if precip_col is not None and pd.to_numeric(df[precip_col], errors="coerce").notna().all():
        out["fcst_is_precip"] = (
            pd.to_numeric(df[precip_col], errors="coerce").round().clip(0, 1).astype(int)
        )
    else:
        out["fcst_is_precip"] = (out["fcst_weathersit"] >= 3).astype(int)
        derived.append("fcst_is_precip")

    # Never use realized 'atemp' — use supplied 'fcst_feels_like' or compute Steadman formula
    feels_col = _find_col(col_map, "fcst_feels_like", "feels_like")
    if feels_col is not None and pd.to_numeric(df[feels_col], errors="coerce").notna().all():
        vals_f = pd.to_numeric(df[feels_col], errors="coerce")
        out["fcst_feels_like"] = (vals_f / 50.0 if float(vals_f.max()) > 1.25 else vals_f).clip(
            0.0, 1.0
        )
    else:
        out["fcst_feels_like"] = compute_apparent_temperature_norm(
            out["fcst_temp"], out["fcst_hum"], out["fcst_windspeed"]
        )
        derived.append("fcst_feels_like")

    # Complete historical/lag features strictly from supplied values or pre-test train_stats
    typ_hr_map: dict[str, float] = train_stats.get("typical_hr_by_weekday", {})
    typ_tot_map: dict[Any, float] = train_stats.get("typical_total_by_weekday", {})
    global_tot = float(train_stats.get("global_median_daily_total", 6136.5))

    def _typ_tot(wd_v: int) -> float:
        return float(typ_tot_map.get(wd_v, typ_tot_map.get(str(wd_v), global_tot)))

    hr_typ_series = pd.Series(
        [
            float(typ_hr_map.get(f"{int(w)}_{int(h)}", global_tot / 24.0))
            for w, h in zip(out["weekday"], out["hr"], strict=True)
        ],
        index=df.index,
        dtype=float,
    )
    prev_wd_series = (out["weekday"] - 1) % 7
    yday_hr_typ_series = pd.Series(
        [
            float(typ_hr_map.get(f"{int(pw)}_{int(h)}", ht))
            for pw, h, ht in zip(prev_wd_series, out["hr"], hr_typ_series, strict=True)
        ],
        index=df.index,
        dtype=float,
    )
    yday_tot_series = pd.Series([_typ_tot(int(pw)) for pw in prev_wd_series], index=df.index)
    r28_baseline = pd.Series(global_tot / 24.0, index=df.index, dtype=float)

    # First attach primary user-supplied lags if available
    for prim_col, fallback_series in (
        ("lag_24", yday_hr_typ_series),
        ("lag_168", hr_typ_series),
        ("prev_day_total", yday_tot_series),
    ):
        found = _find_col(col_map, prim_col)
        if found is not None:
            parsed = pd.to_numeric(df[found], errors="coerce")
            if parsed.isna().any():
                out[prim_col] = parsed.fillna(fallback_series).clip(lower=0.0)
                imputed.append(prim_col)
            else:
                out[prim_col] = parsed.clip(lower=0.0)
        else:
            out[prim_col] = fallback_series
            imputed.append(prim_col)

    secondary_fallbacks: dict[str, pd.Series] = {
        "lag_48": (out["lag_24"] * 0.5 + hr_typ_series * 0.5).clip(lower=0.0),
        "lag_72": hr_typ_series,
        "lag_336": out["lag_168"],
        "last_obs_23h": pd.Series(
            [float(typ_hr_map.get(f"{int(pw)}_23", 102.0)) for pw in prev_wd_series],
            index=df.index,
        ),
        "prev_day_peak": (out["prev_day_total"] * 0.11).clip(lower=50.0),
        "prev_day_evening_mean": (out["prev_day_total"] * 0.062).clip(lower=20.0),
        "same_hr_mean_7d": (0.4 * out["lag_24"] + 0.3 * out["lag_168"] + 0.3 * hr_typ_series),
        "same_hr_mean_28d": hr_typ_series,
        "same_hr_same_worktype_4w": (0.5 * out["lag_168"] + 0.5 * hr_typ_series),
        "rolling_7d_overall_mean": (out["prev_day_total"] / 24.0).clip(lower=1.0),
        "rolling_28d_overall_mean": r28_baseline,
        "prev_day_casual_share": pd.Series(
            np.where(out["is_weekend"] == 1, 0.24, 0.14), index=df.index, dtype=float
        ),
        "yday_mean_temp": out["fcst_temp"],
        "yday_precip_hours": pd.Series(0.0, index=df.index, dtype=float),
        "fcst_temp_delta_vs_yday": pd.Series(0.0, index=df.index, dtype=float),
    }
    for col_name, fallback_s in secondary_fallbacks.items():
        found = _find_col(col_map, col_name)
        if found is not None:
            parsed = pd.to_numeric(df[found], errors="coerce")
            if parsed.isna().any():
                out[col_name] = parsed.fillna(fallback_s)
                imputed.append(col_name)
            else:
                out[col_name] = parsed
        else:
            out[col_name] = fallback_s
            imputed.append(col_name)

    # Trend ratio derives cleanly after rolling_7d and rolling_28d are populated
    trend_col = _find_col(col_map, "trend_ratio_7d_28d")
    if trend_col is not None and pd.to_numeric(df[trend_col], errors="coerce").notna().all():
        out["trend_ratio_7d_28d"] = pd.to_numeric(df[trend_col], errors="coerce").astype(float)
    else:
        out["trend_ratio_7d_28d"] = out["rolling_7d_overall_mean"] / out[
            "rolling_28d_overall_mean"
        ].clip(lower=1.0)
        if trend_col is None and "rolling_7d_overall_mean" not in imputed:
            derived.append("trend_ratio_7d_28d")
        else:
            imputed.append("trend_ratio_7d_28d")

    out["timestamp"] = pd.to_datetime(
        out["dteday"].astype(str), format="%Y-%m-%d", errors="coerce"
    ).fillna(pd.Timestamp("2012-12-12")) + pd.to_timedelta(out["hr"], unit="h")

    # Classify input schema cleanly for audit transparency
    provided_model_cols = sum(1 for c in ALL_FEATURE_COLUMNS if _find_col(col_map, c) is not None)
    if provided_model_cols >= 35:
        detected_schema = f"Full Model Feature Schema ({provided_model_cols}/39 features matched)"
    elif (
        _find_col(col_map, "temp", "weathersit", "windspeed") is not None
        and _find_col(col_map, "temp_c") is None
    ):
        detected_schema = "UCI Hourly / Forecast Feature Schema"
    else:
        detected_schema = "Simplified Operator Feature Schema"

    # Extract optional realized target for post-hoc batch error evaluation only (never used in X)
    actual_series: pd.Series | None = None
    actual_col_used: str | None = None
    for cand in ("cnt", "actual_cnt", "actual_rentals", "actual"):
        found_t = _find_col(col_map, cand)
        if found_t is not None:
            parsed_t = pd.to_numeric(df[found_t], errors="coerce")
            if parsed_t.notna().all():
                actual_series = parsed_t.astype(float)
                actual_col_used = found_t
                break

    if _find_col(col_map, "atemp", "casual", "registered") is not None:
        warnings.append(
            "Detected raw dataset target/realized columns (e.g., target splits or station realized feels-like); "
            "they were strictly excluded from prediction inputs to enforce zero leakage."
        )

    meta = {
        "detected_schema": detected_schema,
        "weather_unit_used": ", ".join(unit_notes) if unit_notes else "baseline weather defaults",
        "derived_fields": sorted(set(derived)),
        "imputed_fields": sorted(set(imputed)),
        "warnings": warnings,
        "actual_series": actual_series,
        "actual_col_used": actual_col_used,
    }
    return out, meta


def predict_and_explain_single_row(
    bundle: dict[str, Any],
    feature_row_df: pd.DataFrame,
    derived_fields: list[str] | None = None,
    imputed_fields: list[str] | None = None,
) -> SinglePredictionResult:
    """Predict hourly demand and produce plain-language TreeSHAP drivers for 1 manual input row."""
    lgbm_model: LightGBMForecaster = bundle["lgbm_model"]
    ref_builder: ComparableReferenceBuilder = bundle["ref_builder"]
    train_stats: dict[str, Any] = bundle["train_stats"]

    pred_df = lgbm_model.predict_frame(feature_row_df)
    y_pred = float(pred_df["y_pred"].iloc[0])
    y_low = float(pred_df["y_low"].iloc[0])
    y_high = float(pred_df["y_high"].iloc[0])

    hr_val = int(feature_row_df["hr"].iloc[0])
    wd_val = int(feature_row_df["weekday"].iloc[0])
    hr_lbl = format_hour_label(hr_val)
    wd_name = WEEKDAY_NAMES[wd_val]

    _, comp_means, _, concept_by_hr = ref_builder.lgbm_hourly_concept_deltas(
        model=lgbm_model,
        day_df=feature_row_df,
        target_transform=lgbm_model.target_transform,
    )
    comp_val = float(comp_means[0])
    delta_comp = y_pred - comp_val
    ref_summary = ref_builder.get_summary_by_weekday(wd_val, hr=hr_val)

    raw_drivers = [
        ConceptContribution(
            concept_id=c_id,
            concept_label=_concept_label(c_id),
            rentals_delta=float(val),
            narrative=_describe_concept(c_id, val, feature_row_df, ref_summary),
        )
        for c_id, val in concept_by_hr[hr_val].items()
        if abs(val) >= 2.0
    ]
    drivers = _sort_drivers_for_direction(raw_drivers, delta_comp)
    for d in drivers:
        assert_no_technical_jargon(d.narrative)

    # Single-hour confidence cue grounded strictly in forecast-time rarity
    is_holiday = int(feature_row_df["holiday"].iloc[0]) == 1
    ws_val = int(feature_row_df["fcst_weathersit"].iloc[0])
    wind_val = float(feature_row_df["fcst_windspeed"].iloc[0])
    mnth_val = int(feature_row_df["mnth"].iloc[0])
    temp_val = float(feature_row_df["fcst_temp"].iloc[0])
    temp_p05 = float(train_stats.get("temp_p05_by_month", {}).get(mnth_val, 0.15))
    wind_p95 = float(train_stats.get("wind_p95", 0.45))

    risk = 0
    caution_reasons: list[str] = []
    if is_holiday:
        risk += 2
        caution_reasons.append("public holidays are sparse in history (<3% of days)")
    if ws_val >= 4:
        risk += 2
        caution_reasons.append("severe storm conditions are extremely rare (<0.1% of hours)")
    elif ws_val >= 3:
        risk += 1
        caution_reasons.append("wet precipitation increases turnout uncertainty")
    if temp_val < temp_p05:
        risk += 1
        caution_reasons.append("temperature falls near the coldest 5% for this month")
    if wind_val > wind_p95:
        risk += 1
        caution_reasons.append("gust speeds lie in the windiest historical tier")

    if risk >= 2:
        conf_level = "Low"
        conf_note = (
            "Lower reliability for this custom scenario: " + "; ".join(caution_reasons[:2]) + "."
        )
    elif risk == 1:
        conf_level = "Moderate"
        conf_note = "Moderate reliability: " + "; ".join(caution_reasons[:2]) + "."
    else:
        conf_level = "High"
        conf_note = (
            f"High reliability: {WEATHER_LABELS.get(ws_val, 'Normal').lower()} conditions fit "
            f"well-represented patterns for a {wd_name} at {hr_lbl}."
        )
    assert_no_technical_jargon(conf_note)

    resolved = {col: float(feature_row_df[col].iloc[0]) for col in ALL_FEATURE_COLUMNS}
    return SinglePredictionResult(
        y_pred=y_pred,
        y_low=y_low,
        y_high=y_high,
        comparable_typical=comp_val,
        delta_vs_comparable=delta_comp,
        hour_label=hr_lbl,
        weekday_name=wd_name,
        confidence_level=conf_level,
        confidence_note=conf_note,
        drivers=drivers,
        derived_fields=derived_fields or [],
        imputed_fields=imputed_fields or [],
        resolved_features=resolved,
    )


def _write_styled_excel_bytes(
    pred_df: pd.DataFrame,
    audit_rows: list[tuple[str, Any]],
) -> bytes:
    """Serialize predicted DataFrame and Audit Summary into a clean styled .xlsx workbook."""
    wb = openpyxl.Workbook()
    ws_pred = wb.active
    ws_pred.title = "Predictions"

    headers = list(pred_df.columns)
    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    pred_col_fill = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    pred_col_names = {
        "hour_label",
        "predicted_rentals",
        "range_low_80",
        "range_high_80",
        "actual_rentals",
        "abs_error",
    }

    for c_idx, h in enumerate(headers, start=1):
        cell = ws_pred.cell(row=1, column=c_idx, value=str(h))
        cell.font = header_font
        cell.fill = pred_col_fill if h in pred_col_names else header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r_idx, row in enumerate(pred_df.itertuples(index=False, name=None), start=2):
        for c_idx, val in enumerate(row, start=1):
            col_name = headers[c_idx - 1]
            clean_val: Any
            if pd.isna(val):
                clean_val = None
            elif isinstance(val, bool | np.bool_):
                clean_val = bool(val)
            elif isinstance(val, np.integer | int):
                clean_val = int(val)
            elif isinstance(val, np.floating | float):
                clean_val = float(val)
            elif isinstance(val, pd.Timestamp | dt.datetime | dt.date):
                clean_val = (
                    val.isoformat()[:19]
                    if isinstance(val, pd.Timestamp | dt.datetime)
                    else val.isoformat()
                )
            else:
                clean_val = str(val)
            cell = ws_pred.cell(row=r_idx, column=c_idx, value=clean_val)
            if col_name in {
                "predicted_rentals",
                "range_low_80",
                "range_high_80",
                "abs_error",
            } and isinstance(clean_val, int | float):
                cell.number_format = "#,##0.0"

    ws_pred.freeze_panes = "A2"
    ws_pred.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(pred_df) + 1}"
    for c_idx, h in enumerate(headers, start=1):
        sample_len = max([len(str(h)), *(len(str(v)) for v in pred_df[h].head(50))], default=10)
        ws_pred.column_dimensions[get_column_letter(c_idx)].width = min(max(sample_len + 4, 12), 34)

    ws_audit = wb.create_sheet("Summary_and_Audit")
    ws_audit.cell(row=1, column=1, value="Field").font = header_font
    ws_audit.cell(row=1, column=1).fill = header_fill
    ws_audit.cell(row=1, column=2, value="Value").font = header_font
    ws_audit.cell(row=1, column=2).fill = header_fill
    for r_idx, (k, v) in enumerate(audit_rows, start=2):
        ws_audit.cell(row=r_idx, column=1, value=str(k)).font = Font(bold=True)
        ws_audit.cell(row=r_idx, column=2, value=str(v))
    ws_audit.column_dimensions["A"].width = 34
    ws_audit.column_dimensions["B"].width = 86

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


def inspect_excel_sheets(excel_source: bytes | io.BytesIO | Any) -> list[str]:
    """Return worksheet names inside an uploaded .xlsx file, raising clear ValueError if invalid."""
    raw_bytes = excel_source.getvalue() if hasattr(excel_source, "getvalue") else excel_source
    if not raw_bytes:
        raise ValueError("Uploaded file is empty (0 bytes).")
    try:
        xl = pd.ExcelFile(io.BytesIO(raw_bytes), engine="openpyxl")
    except Exception as exc:
        raise ValueError(
            "Unable to read Excel workbook. Upload a valid '.xlsx' file created in Excel/Calc."
        ) from exc
    if not xl.sheet_names:
        raise ValueError("Uploaded Excel workbook contains no worksheets.")
    return list(xl.sheet_names)


def run_batch_excel_prediction(
    bundle: dict[str, Any],
    excel_source: bytes | io.BytesIO | Any,
    sheet_name: str | None = None,
    weather_unit_mode: str = "auto",
) -> BatchExcelResult:
    """Read uploaded .xlsx feature sheet, predict all rows with Tuned LightGBM, and export .xlsx."""
    raw_bytes = excel_source.getvalue() if hasattr(excel_source, "getvalue") else excel_source
    sheets = inspect_excel_sheets(raw_bytes)

    chosen_sheet = sheet_name
    if chosen_sheet is None or chosen_sheet not in sheets:
        non_guide = [
            s
            for s in sheets
            if s.lower() not in {"field_guide", "instructions", "summary_and_audit"}
        ]
        chosen_sheet = non_guide[0] if non_guide else sheets[0]

    raw_df = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=chosen_sheet, engine="openpyxl")
    raw_df_clean = raw_df.dropna(how="all").reset_index(drop=True)

    train_stats: dict[str, Any] = bundle["train_stats"]
    lgbm_model: LightGBMForecaster = bundle["lgbm_model"]

    featurized_df, meta = prepare_model_feature_frame(
        raw_df_clean,
        train_stats=train_stats,
        weather_unit_mode=weather_unit_mode,
    )
    preds = lgbm_model.predict_frame(featurized_df)

    result_df = raw_df_clean.copy()
    # Avoid duplicating output columns if re-uploading an output sheet
    for col_drop in (
        "hour_label",
        "predicted_rentals",
        "range_low_80",
        "range_high_80",
        "abs_error",
    ):
        if col_drop in result_df.columns:
            result_df = result_df.drop(columns=[col_drop])

    result_df["hour_label"] = [format_hour_label(int(h)) for h in featurized_df["hr"]]
    result_df["predicted_rentals"] = np.round(preds["y_pred"].to_numpy(dtype=float), 1)
    result_df["range_low_80"] = np.round(preds["y_low"].to_numpy(dtype=float), 1)
    result_df["range_high_80"] = np.round(preds["y_high"].to_numpy(dtype=float), 1)

    eval_metrics: dict[str, float] | None = None
    actual_series: pd.Series | None = meta["actual_series"]
    if actual_series is not None and len(actual_series) == len(result_df):
        y_true = actual_series.to_numpy(dtype=float)
        y_hat = preds["y_pred"].to_numpy(dtype=float)
        result_df["abs_error"] = np.round(np.abs(y_true - y_hat), 1)
        eval_metrics = {
            "mae": round(float(mean_absolute_error(y_true, y_hat)), 2),
            "rmse": round(float(root_mean_squared_error(y_true, y_hat)), 2),
            "total_actual": round(float(np.sum(y_true)), 1),
        }

    total_pred = float(preds["y_pred"].sum())
    mean_pred = float(preds["y_pred"].mean())
    min_pred = float(preds["y_pred"].min())
    max_pred = float(preds["y_pred"].max())
    peak_idx = int(np.argmax(preds["y_pred"].to_numpy(dtype=float)))
    peak_day = str(featurized_df["dteday"].iloc[peak_idx])
    peak_hr = format_hour_label(int(featurized_df["hr"].iloc[peak_idx]))
    peak_summary = f"{peak_day} at {peak_hr} ({max_pred:,.0f} bikes)"

    audit_rows: list[tuple[str, Any]] = [
        ("Model", lgbm_model.display_name),
        ("Processed timestamp (UTC)", dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")),
        ("Worksheet processed", chosen_sheet),
        ("Rows scored", len(result_df)),
        ("Detected input schema", meta["detected_schema"]),
        ("Weather scale resolution", meta["weather_unit_used"]),
        ("Total predicted rentals", f"{total_pred:,.1f}"),
        ("Mean predicted hourly rentals", f"{mean_pred:,.1f}"),
        ("Peak predicted hour", peak_summary),
        ("Auto-derived columns", ", ".join(meta["derived_fields"]) or "None"),
        ("Baseline-imputed columns", ", ".join(meta["imputed_fields"]) or "None"),
        (
            "Target leakage safeguard",
            "Target columns (cnt/casual/registered/realized atemp) excluded from inference features",
        ),
    ]
    if eval_metrics is not None:
        audit_rows.append(
            (
                f"Post-hoc accuracy vs '{meta['actual_col_used']}'",
                f"MAE {eval_metrics['mae']:.2f} | RMSE {eval_metrics['rmse']:.2f}",
            )
        )

    out_bytes = _write_styled_excel_bytes(result_df, audit_rows)
    return BatchExcelResult(
        result_df=result_df,
        output_excel_bytes=out_bytes,
        sheet_name=chosen_sheet,
        available_sheets=sheets,
        row_count=len(result_df),
        total_predicted=total_pred,
        mean_predicted=mean_pred,
        min_predicted=min_pred,
        max_predicted=max_pred,
        peak_row_summary=peak_summary,
        detected_schema=meta["detected_schema"],
        weather_unit_used=meta["weather_unit_used"],
        derived_fields=meta["derived_fields"],
        imputed_fields=meta["imputed_fields"],
        warnings=meta["warnings"],
        eval_metrics=eval_metrics,
    )


def build_sample_excel_workbooks(train_stats: dict[str, Any]) -> tuple[bytes, bytes]:
    """Build two ready-to-upload .xlsx samples: (simple_operator_template, full_test_sample)."""
    # 1. Operator-friendly 24-hour template sheet
    sample_date = dt.date(2012, 12, 12)
    rows: list[dict[str, Any]] = []
    hourly_temp_curve = [
        7.5,
        7.2,
        6.8,
        6.5,
        6.4,
        6.8,
        7.6,
        8.9,
        10.4,
        12.1,
        13.5,
        14.6,
        15.2,
        15.6,
        15.4,
        14.8,
        13.9,
        12.6,
        11.4,
        10.5,
        9.8,
        9.2,
        8.7,
        8.1,
    ]
    for hr in range(24):
        defaults = default_feature_context(
            train_stats,
            dteday=sample_date,
            hr=hr,
            holiday=0,
            workingday=1,
            fcst_temp_c=hourly_temp_curve[hr],
            fcst_hum_pct=70.0,
            fcst_wind_kmh=13.5,
            fcst_weathersit=1,
        )
        rows.append(
            {
                "dteday": sample_date.isoformat(),
                "hr": hr,
                "workingday": 1,
                "holiday": 0,
                "temp_c": round(hourly_temp_curve[hr], 1),
                "hum_pct": 70.0,
                "windspeed_kmh": 13.5,
                "weathersit": 1,
                "lag_24": round(defaults["lag_24"], 0),
                "lag_168": round(defaults["lag_168"], 0),
                "prev_day_total": round(defaults["prev_day_total"], 0),
            }
        )
    simple_df = pd.DataFrame(rows)

    wb_simple = openpyxl.Workbook()
    ws_s = wb_simple.active
    ws_s.title = "Test_Features"
    headers_s = list(simple_df.columns)
    for c_idx, h in enumerate(headers_s, start=1):
        c = ws_s.cell(row=1, column=c_idx, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    for r_idx, row in enumerate(simple_df.itertuples(index=False, name=None), start=2):
        for c_idx, val in enumerate(row, start=1):
            ws_s.cell(row=r_idx, column=c_idx, value=val)
            ws_s.column_dimensions[get_column_letter(c_idx)].width = 16

    ws_guide = wb_simple.create_sheet("Field_Guide")
    guide_rows = [
        ("Column", "Required", "Accepted Values & Units"),
        (
            "dteday",
            "Recommended",
            "ISO date YYYY-MM-DD (weekday encoding 0=Sun..6=Sat is auto-derived)",
        ),
        ("hr", "Required", "Integer hour 0 to 23"),
        (
            "workingday",
            "Optional",
            "1 = regular workday, 0 = weekend or holiday (auto-derived if omitted)",
        ),
        ("holiday", "Optional", "1 = official public holiday, 0 = normal day"),
        (
            "temp_c",
            "Recommended",
            "Forecasted temperature in Celsius (°C); or use UCI normalized 'fcst_temp' [0–1]",
        ),
        (
            "hum_pct",
            "Recommended",
            "Forecasted relative humidity (%) 0–100; or normalized 'fcst_hum' [0–1]",
        ),
        (
            "windspeed_kmh",
            "Recommended",
            "Forecasted wind speed (km/h) 0–67; or normalized 'fcst_windspeed' [0–1]",
        ),
        ("weathersit", "Recommended", "1=Clear, 2=Cloudy/Misty, 3=Light Rain/Snow, 4=Severe Storm"),
        (
            "lag_24 / lag_168 / prev_day_total",
            "Optional",
            "Recent ridership counts; baseline medians are imputed cleanly if omitted",
        ),
    ]
    for r_idx, tup in enumerate(guide_rows, start=1):
        for c_idx, v in enumerate(tup, start=1):
            cell = ws_guide.cell(row=r_idx, column=c_idx, value=v)
            if r_idx == 1:
                cell.font = Font(bold=True)
    ws_guide.column_dimensions["A"].width = 30
    ws_guide.column_dimensions["B"].width = 14
    ws_guide.column_dimensions["C"].width = 74

    buf_simple = io.BytesIO()
    wb_simple.save(buf_simple)
    buf_simple.seek(0)

    # 2. Full 39-feature held-out test feature sample (3 consecutive test days = 72 rows)
    test_features_path = ARTIFACTS_DIR / "test_features.csv"
    if test_features_path.exists():
        tf = pd.read_csv(test_features_path)
        sample_cols = ["dteday", *ALL_FEATURE_COLUMNS]
        sample_df = tf[tf["dteday"].isin(["2012-12-11", "2012-12-12", "2012-12-13"])][
            sample_cols
        ].reset_index(drop=True)
    else:
        sample_df = simple_df

    wb_full = openpyxl.Workbook()
    ws_f = wb_full.active
    ws_f.title = "HeldOut_Test_Features"
    for c_idx, h in enumerate(sample_df.columns, start=1):
        c = ws_f.cell(row=1, column=c_idx, value=h)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
        ws_f.column_dimensions[get_column_letter(c_idx)].width = max(len(str(h)) + 3, 12)
    for r_idx, row in enumerate(sample_df.itertuples(index=False, name=None), start=2):
        for c_idx, val in enumerate(row, start=1):
            ws_f.cell(
                row=r_idx,
                column=c_idx,
                value=float(val)
                if isinstance(val, np.floating | float)
                else (int(val) if isinstance(val, np.integer | int) else str(val)),
            )

    buf_full = io.BytesIO()
    wb_full.save(buf_full)
    buf_full.seek(0)
    return buf_simple.getvalue(), buf_full.getvalue()
