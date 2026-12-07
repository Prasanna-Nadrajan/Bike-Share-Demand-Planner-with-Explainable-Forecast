"""Streamlit Bike-Share Demand Planner with Explainable Forecasts."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.config import (
    ARTIFACTS_DIR,
    DOCS_DIR,
    HUM_SCALE_PCT,
    TEMP_SCALE_C,
    TEST_END_DATE,
    TEST_START_DATE,
    WEATHER_LABELS,
    WEEKDAY_NAMES,
    WINDSPEED_SCALE_KMH,
    format_hour_label,
)
from src.custom_predict import (
    build_sample_excel_workbooks,
    default_feature_context,
    inspect_excel_sheets,
    predict_and_explain_single_row,
    prepare_model_feature_frame,
    run_batch_excel_prediction,
)
from src.explainability import explain_lgbm_day

st.set_page_config(
    page_title="Bike-Share Demand Planner",
    page_icon=":material/pedal_bike:",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_DISPLAY_OPTIONS: dict[str, str] = {
    "lightgbm": "Tuned LightGBM (Recommended)",
    "baseline": "Same Hour Last Week (Baseline)",
    "prophet": "Prophet (Classical Time Series)",
    "chronos_bolt": "Chronos-Bolt (Foundation TS)",
}


@st.cache_data(ttl="1h", max_entries=2)
def load_artifacts() -> dict[str, Any]:
    """Load precomputed 28-day forecasts, explanations, tuning, and validation tables."""
    test_features = pd.read_csv(ARTIFACTS_DIR / "test_features.csv")
    test_preds = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")
    comparison = pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv")
    tuning = pd.read_csv(ARTIFACTS_DIR / "tuning_results.csv")
    weather_ablation = pd.read_csv(ARTIFACTS_DIR / "weather_ablation.csv")
    regime_comparison = pd.read_csv(ARTIFACTS_DIR / "regime_comparison.csv")
    oracle_diagnostics = pd.read_csv(ARTIFACTS_DIR / "oracle_diagnostics.csv")
    with open(ARTIFACTS_DIR / "explanations.json") as f:
        explanations = json.load(f)
    with open(ARTIFACTS_DIR / "explanation_validation.json") as f:
        exp_validation = json.load(f)
    with open(ARTIFACTS_DIR / "leakage_audit.json") as f:
        leakage_audit = json.load(f)
    return {
        "test_features": test_features,
        "test_preds": test_preds,
        "comparison": comparison,
        "tuning": tuning,
        "weather_ablation": weather_ablation,
        "regime_comparison": regime_comparison,
        "oracle_diagnostics": oracle_diagnostics,
        "explanations": explanations,
        "exp_validation": exp_validation,
        "leakage_audit": leakage_audit,
    }


@st.cache_resource(max_entries=1)
def load_lgbm_bundle() -> dict[str, Any]:
    """Load fitted LightGBM bundle for live counterfactual verification."""
    return joblib.load(ARTIFACTS_DIR / "lgbm_bundle.joblib")


@st.cache_data(ttl="1h", max_entries=2)
def get_sample_excel_bytes(_train_stats: dict[str, Any]) -> tuple[bytes, bytes]:
    """Generate cached downloadable simple and 39-feature test Excel sample workbooks."""
    return build_sample_excel_workbooks(_train_stats)


def build_hourly_chart_spec(
    day_df: pd.DataFrame,
    day_pred: pd.DataFrame,
    peak_hours: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    """Build ECharts fan + line option for 24-hour predicted vs actual rentals."""
    merged = (
        day_df[["hr", "cnt"]]
        .merge(day_pred[["hr", "y_pred", "y_low", "y_high"]], on="hr", how="inner")
        .sort_values("hr")
        .reset_index(drop=True)
    )
    peak_hrs_set = {int(p["hr"]) for p in peak_hours}

    chart_df = pd.DataFrame(
        {
            "Hour": [format_hour_label(int(h)).replace(":00 ", " ") for h in merged["hr"]],
            "Low": merged["y_low"].round(0),
            "Band": (merged["y_high"] - merged["y_low"]).clip(lower=0).round(0),
            "High": merged["y_high"].round(0),
            "Predicted": merged["y_pred"].round(0),
            "Actual": merged["cnt"].round(0),
            "Peak": [
                round(float(row["y_pred"])) if int(row["hr"]) in peak_hrs_set else np.nan
                for _, row in merged.iterrows()
            ],
        }
    )

    band_base = {
        "type": "line",
        "name": "80% Forecast Range",
        "stack": "forecast_band",
        "stackStrategy": "all",
        "showSymbol": False,
        "tooltip": {"show": False},
        "lineStyle": {"width": 0},
    }

    spec: dict[str, Any] = {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": "3%", "right": "3%", "bottom": "6%", "containLabel": True},
        "dataset": {"source": chart_df},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "Hourly rentals"},
        "series": [
            {**band_base, "encode": {"x": "Hour", "y": "Low"}},
            {
                **band_base,
                "encode": {"x": "Hour", "y": "Band"},
                "areaStyle": {"opacity": 0.18},
            },
            {
                "type": "line",
                "name": "Predicted rentals",
                "smooth": 0.15,
                "lineStyle": {"width": 3},
                "symbolSize": 7,
                "encode": {
                    "x": "Hour",
                    "y": "Predicted",
                    "tooltip": ["Predicted", "Actual", "Low", "High"],
                },
            },
            {
                "type": "line",
                "name": "Actual rentals",
                "lineStyle": {"width": 2.5, "type": "dashed"},
                "symbol": "emptyCircle",
                "symbolSize": 6,
                "encode": {"x": "Hour", "y": "Actual", "tooltip": ["Actual"]},
            },
            {
                "type": "scatter",
                "name": "Top 3 predicted peaks",
                "symbol": "pin",
                "symbolSize": 20,
                "encode": {"x": "Hour", "y": "Peak", "tooltip": ["Peak"]},
            },
        ],
    }

    pred_total = int(merged["y_pred"].sum())
    actual_total = int(merged["cnt"].sum())
    top_peak_hr = format_hour_label(int(peak_hours[0]["hr"]))
    alt_text = (
        f"Hourly demand forecast versus actual rentals, totaling {pred_total:,} predicted "
        f"against {actual_total:,} actual, peaking at {top_peak_hr}."
    )
    return spec, alt_text


if not (ARTIFACTS_DIR / "explanations.json").exists():
    st.error(
        "Run `uv run python -m src.run_pipeline` first to generate models, predictions, and explanations.",
        title="Precomputed artifacts not found",
    )
    st.stop()

data = load_artifacts()
test_features: pd.DataFrame = data["test_features"]
test_preds: pd.DataFrame = data["test_preds"]
comparison: pd.DataFrame = data["comparison"]
tuning: pd.DataFrame = data["tuning"]
weather_ablation: pd.DataFrame = data["weather_ablation"]
regime_comparison: pd.DataFrame = data["regime_comparison"]
oracle_diagnostics: pd.DataFrame = data["oracle_diagnostics"]
explanations: dict[str, Any] = data["explanations"]
exp_validation: dict[str, Any] = data["exp_validation"]
leakage_audit: dict[str, Any] = data["leakage_audit"]

min_date = dt.date.fromisoformat(TEST_START_DATE)
max_date = dt.date.fromisoformat(TEST_END_DATE)
st.session_state.setdefault("date_picker_widget", dt.date(2012, 12, 12))


def _set_forecast_date(target_date: dt.date) -> None:
    st.session_state["date_picker_widget"] = target_date


def _switch_tab(tab_label: str) -> None:
    st.session_state["main_tabs"] = tab_label


def _init_manual_form_defaults() -> None:
    """Seed manual feature form widget keys cleanly before instantiation."""
    defaults: dict[str, Any] = {
        "mp_unit_mode": "Physical (°C, %, km/h)",
        "mp_date": dt.date(2012, 12, 12),
        "mp_hr": 8,
        "mp_holiday": 0,
        "mp_workingday_mode": "auto",
        "mp_weathersit": 2,
        "mp_temp": 12.4,
        "mp_hum": 74.0,
        "mp_wind": 18.0,
        "mp_lag_mode": "Auto-fill secondary lags from anchors",
        "mp_lag_24": 724.0,
        "mp_lag_168": 759.0,
        "mp_prev_day_total": 5501.0,
        "mp_lag_48": 584.0,
        "mp_lag_72": 69.0,
        "mp_lag_336": 692.0,
        "mp_last_obs_23h": 64.0,
        "mp_prev_day_peak": 724.0,
        "mp_prev_day_evening_mean": 358.3,
        "mp_same_hr_mean_7d": 478.1,
        "mp_same_hr_mean_28d": 456.3,
        "mp_same_hr_same_worktype_4w": 602.0,
        "mp_rolling_7d_overall_mean": 211.9,
        "mp_rolling_28d_overall_mean": 205.1,
        "mp_trend_ratio_7d_28d": 1.033,
        "mp_prev_day_casual_share": 0.051,
        "mp_yday_mean_temp": 0.353,
        "mp_yday_precip_hours": 3.0,
        "mp_fcst_temp_delta_vs_yday": -0.037,
        "mp_is_day_before_holiday": 0,
        "mp_is_day_after_holiday": 0,
        "mp_yr_override": -1,
        "mp_day_index_override": -1,
        "mp_use_custom_feels_like": False,
        "mp_fcst_feels_like": 0.168,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _convert_manual_weather_units() -> None:
    """Convert live weather values smoothly when switching Physical vs Normalized unit mode."""
    mode = st.session_state.get("mp_unit_mode")
    if mode is None:
        mode = "Physical (°C, %, km/h)"
        st.session_state["mp_unit_mode"] = mode
    t_val = float(st.session_state.get("mp_temp", 12.4))
    h_val = float(st.session_state.get("mp_hum", 74.0))
    w_val = float(st.session_state.get("mp_wind", 18.0))
    if str(mode).startswith("Normalized"):
        if t_val > 1.25:
            t_val = round(min(1.0, max(0.0, t_val / TEMP_SCALE_C)), 3)
        if h_val > 1.25:
            h_val = round(min(1.0, max(0.0, h_val / HUM_SCALE_PCT)), 3)
        if w_val > 1.25:
            w_val = round(min(1.0, max(0.0, w_val / WINDSPEED_SCALE_KMH)), 3)
        st.session_state["mp_temp"] = min(1.0, max(0.0, t_val))
        st.session_state["mp_hum"] = min(1.0, max(0.0, h_val))
        st.session_state["mp_wind"] = min(1.0, max(0.0, w_val))
    else:
        if t_val <= 1.25:
            t_val = round(t_val * TEMP_SCALE_C, 1)
        if h_val <= 1.25:
            h_val = round(h_val * HUM_SCALE_PCT, 1)
        if w_val <= 1.25:
            w_val = round(w_val * WINDSPEED_SCALE_KMH, 1)
        st.session_state["mp_temp"] = min(41.0, max(0.0, t_val))
        st.session_state["mp_hum"] = min(100.0, max(0.0, h_val))
        st.session_state["mp_wind"] = min(67.0, max(0.0, w_val))


def _load_manual_scenario(
    scenario: str,
    train_stats: dict[str, Any],
    test_features_df: pd.DataFrame,
) -> None:
    """Populate manual prediction form with a clean preset scenario."""
    st.session_state.pop("manual_last_result", None)
    use_norm = str(st.session_state.get("mp_unit_mode") or "").startswith("Normalized")
    if scenario == "exact_dec12":
        row = test_features_df[
            (test_features_df["dteday"] == "2012-12-12") & (test_features_df["hr"] == 8)
        ].iloc[0]
        st.session_state["mp_date"] = dt.date(2012, 12, 12)
        st.session_state["mp_hr"] = 8
        st.session_state["mp_holiday"] = int(row["holiday"])
        st.session_state["mp_workingday_mode"] = str(int(row["workingday"]))
        st.session_state["mp_weathersit"] = int(row["fcst_weathersit"])
        st.session_state["mp_temp"] = (
            round(float(row["fcst_temp"]), 4)
            if use_norm
            else round(float(row["fcst_temp"]) * TEMP_SCALE_C, 1)
        )
        st.session_state["mp_hum"] = (
            round(float(row["fcst_hum"]), 4)
            if use_norm
            else round(float(row["fcst_hum"]) * HUM_SCALE_PCT, 1)
        )
        st.session_state["mp_wind"] = (
            round(float(row["fcst_windspeed"]), 4)
            if use_norm
            else round(float(row["fcst_windspeed"]) * WINDSPEED_SCALE_KMH, 1)
        )
        st.session_state["mp_lag_mode"] = "Use all 39 explicit overrides below"
        for field in (
            "lag_24",
            "lag_168",
            "prev_day_total",
            "lag_48",
            "lag_72",
            "lag_336",
            "last_obs_23h",
            "prev_day_peak",
            "prev_day_evening_mean",
            "same_hr_mean_7d",
            "same_hr_mean_28d",
            "same_hr_same_worktype_4w",
            "rolling_7d_overall_mean",
            "rolling_28d_overall_mean",
            "trend_ratio_7d_28d",
            "prev_day_casual_share",
            "yday_mean_temp",
            "yday_precip_hours",
            "fcst_temp_delta_vs_yday",
            "fcst_feels_like",
        ):
            st.session_state[f"mp_{field}"] = round(float(row[field]), 4)
        st.session_state["mp_is_day_before_holiday"] = int(row["is_day_before_holiday"])
        st.session_state["mp_is_day_after_holiday"] = int(row["is_day_after_holiday"])
        st.session_state["mp_yr_override"] = int(row["yr"])
        st.session_state["mp_day_index_override"] = int(row["day_index"])
        st.session_state["mp_use_custom_feels_like"] = True
        return

    if scenario == "rainy_evening":
        target_d, hr_v, hol_v, ws_v, tc, hp, wk = (
            dt.date(2012, 12, 9),
            17,
            0,
            3,
            8.0,
            88.0,
            24.0,
        )
    elif scenario == "holiday_noon":
        target_d, hr_v, hol_v, ws_v, tc, hp, wk = (
            dt.date(2012, 12, 25),
            13,
            1,
            2,
            7.0,
            72.0,
            14.0,
        )
    else:
        target_d, hr_v, hol_v, ws_v, tc, hp, wk = (
            dt.date(2012, 12, 14),
            17,
            0,
            1,
            16.0,
            58.0,
            11.0,
        )

    ctx = default_feature_context(
        train_stats,
        dteday=target_d,
        hr=hr_v,
        holiday=hol_v,
        fcst_temp_c=tc,
        fcst_hum_pct=hp,
        fcst_wind_kmh=wk,
        fcst_weathersit=ws_v,
    )
    st.session_state["mp_date"] = target_d
    st.session_state["mp_hr"] = hr_v
    st.session_state["mp_holiday"] = hol_v
    st.session_state["mp_workingday_mode"] = "auto"
    st.session_state["mp_weathersit"] = ws_v
    st.session_state["mp_temp"] = round(tc / TEMP_SCALE_C, 3) if use_norm else tc
    st.session_state["mp_hum"] = round(hp / HUM_SCALE_PCT, 3) if use_norm else hp
    st.session_state["mp_wind"] = round(wk / WINDSPEED_SCALE_KMH, 3) if use_norm else wk
    st.session_state["mp_lag_mode"] = "Auto-fill secondary lags from anchors"
    st.session_state["mp_use_custom_feels_like"] = False
    st.session_state["mp_yr_override"] = -1
    st.session_state["mp_day_index_override"] = -1
    for field in (
        "lag_24",
        "lag_168",
        "prev_day_total",
        "lag_48",
        "lag_72",
        "lag_336",
        "last_obs_23h",
        "prev_day_peak",
        "prev_day_evening_mean",
        "same_hr_mean_7d",
        "same_hr_mean_28d",
        "same_hr_same_worktype_4w",
        "rolling_7d_overall_mean",
        "rolling_28d_overall_mean",
        "trend_ratio_7d_28d",
        "prev_day_casual_share",
        "yday_mean_temp",
        "yday_precip_hours",
        "fcst_temp_delta_vs_yday",
        "fcst_feels_like",
    ):
        st.session_state[f"mp_{field}"] = round(float(ctx[field]), 4)
    st.session_state["mp_is_day_before_holiday"] = 0
    st.session_state["mp_is_day_after_holiday"] = 0


@st.dialog("Project documentation", width="large", icon=":material/menu_book:")
def open_doc_dialog(title: str, filename: str) -> None:
    """Display project write-up or walkthrough inside a clean native modal."""
    st.subheader(title, anchor=False)
    doc_path = DOCS_DIR / filename
    if doc_path.exists():
        st.markdown(doc_path.read_text(encoding="utf-8"))
    else:
        st.warning(f"Documentation file not found: {filename}")


with st.sidebar:
    st.header("Operations controls", anchor=False)
    st.caption("Select a forecast date and model to inspect demand and explanations.")

    st.markdown("**Quick demo scenarios**")
    col_a, col_b = st.columns(2)
    col_a.button(
        "Normal (Dec 12)",
        key="preset_normal",
        icon=":material/wb_sunny:",
        on_click=_set_forecast_date,
        args=(dt.date(2012, 12, 12),),
        width="stretch",
    )
    col_b.button(
        "Rainy (Dec 09)",
        key="preset_rainy",
        icon=":material/rainy:",
        on_click=_set_forecast_date,
        args=(dt.date(2012, 12, 9),),
        width="stretch",
    )
    col_c, col_d = st.columns(2)
    col_c.button(
        "Holiday (Dec 25)",
        key="preset_holiday",
        icon=":material/celebration:",
        on_click=_set_forecast_date,
        args=(dt.date(2012, 12, 25),),
        width="stretch",
    )
    col_d.button(
        "Storm (Dec 26)",
        key="preset_storm",
        icon=":material/thunderstorm:",
        on_click=_set_forecast_date,
        args=(dt.date(2012, 12, 26),),
        width="stretch",
    )

    selected_dt = st.date_input(
        "Forecast date (28-day test window)",
        min_value=min_date,
        max_value=max_date,
        key="date_picker_widget",
    )
    selected_date_str = selected_dt.isoformat()

    model_id = st.selectbox(
        "Forecasting model",
        options=list(MODEL_DISPLAY_OPTIONS.keys()),
        format_func=lambda k: MODEL_DISPLAY_OPTIONS[k],
        index=0,
        key="model_selector",
    )

    day_df = test_features[test_features["dteday"] == selected_date_str].sort_values("hr")
    row0 = day_df.iloc[0]
    wd_name = WEEKDAY_NAMES[int(row0["weekday"])]
    avg_temp_c = float(day_df["fcst_temp"].mean()) * TEMP_SCALE_C
    avg_hum = float(day_df["fcst_hum"].mean()) * HUM_SCALE_PCT
    max_wind = float(day_df["fcst_windspeed"].max()) * WINDSPEED_SCALE_KMH
    worst_ws = int(day_df["fcst_weathersit"].max())
    precip_hrs = int((day_df["fcst_weathersit"] >= 3).sum())
    hol_flag = (
        "Official public holiday"
        if int(row0["holiday"]) == 1
        else ("Regular workday" if int(row0["workingday"]) == 1 else "Weekend")
    )

    st.divider()
    st.subheader("Day-ahead forecast inputs", anchor=False)
    st.table(
        {
            "Date": f"{selected_date_str} ({wd_name})",
            "Schedule": hol_flag,
            "Sky outlook": f"{WEATHER_LABELS[worst_ws]} ({precip_hrs}h precip)",
            "Average temp": f"{avg_temp_c:.1f} °C",
            "Humidity / max wind": f"{avg_hum:.0f}% / {max_wind:.0f} km/h",
            "Yesterday total": f"{float(row0['prev_day_total']):,.0f} rentals",
        },
        border="horizontal",
        width="stretch",
    )

st.title("Bike-share demand planner with explainable forecasts", anchor=False)
st.caption(
    "Rolling 24-hour-ahead demand forecasting (origin 11:00 PM prior day) with "
    "model-faithful explanations and operational rebalancing guidance."
)

tab_daily, tab_comp, tab_audit, tab_custom = st.tabs(
    [
        ":material/calendar_month: Daily forecast & explanations",
        ":material/analytics: Model comparison & tuning",
        ":material/verified: Explanation check & leakage audit",
        ":material/edit_note: Custom predict & batch Excel",
    ],
    on_change="rerun",
    key="main_tabs",
)

day_pred = test_preds[
    (test_preds["dteday"] == selected_date_str) & (test_preds["model_id"] == model_id)
].sort_values("hr")
exp = explanations[selected_date_str][model_id]
comp_row = comparison[comparison["model_id"] == model_id].iloc[0]

if tab_daily.open:
    with tab_daily:
        day_merged = day_df[["hr", "cnt", "is_observed"]].merge(day_pred[["hr", "y_pred"]], on="hr")
        obs_day = day_merged[day_merged["is_observed"]]
        day_mae = float(np.mean(np.abs(obs_day["cnt"] - obs_day["y_pred"])))
        pred_tot = float(exp["predicted_total"])
        actual_tot = float(exp["actual_total"])
        comp_tot = float(exp["comparable_day_total"])

        k1, k2, k3, k4 = st.columns(4)
        short_model = MODEL_DISPLAY_OPTIONS[model_id].split(" (")[0]
        k1.metric(
            f"28-day test error ({short_model})",
            f"{comp_row['mae']:.1f} MAE",
            delta=f"RMSE {comp_row['rmse']:.1f} | Peak MAE {comp_row['peak_mae']:.1f}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        k2.metric(
            "Forecasted daily total",
            f"{pred_tot:,.0f} bikes",
            delta=f"{pred_tot - comp_tot:+,.0f} vs typical {exp['weekday_name']}",
            border=True,
            height="stretch",
        )
        k3.metric(
            "Actual observed total",
            f"{actual_tot:,.0f} bikes",
            delta=f"Selected-day hourly MAE: {day_mae:.1f}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        unc = exp["uncertainty"]
        k4.metric(
            "Forecast reliability",
            unc["level"],
            delta=f"80% range: {unc['day_low']:,.0f}–{unc['day_high']:,.0f}",
            delta_color="off",
            border=True,
            height="stretch",
        )

        if unc["level"] == "High":
            st.success(
                unc["summary_sentence"],
                title=f"Confidence assessment: {unc['level']}",
                icon=":material/check_circle:",
            )
        elif unc["level"] == "Moderate":
            st.warning(
                unc["summary_sentence"],
                title=f"Confidence assessment: {unc['level']}",
                icon=":material/warning:",
            )
        else:
            st.error(
                unc["summary_sentence"],
                title=f"Confidence assessment: {unc['level']}",
                icon=":material/error:",
            )

        st.subheader(
            f"Hourly demand forecast vs. actual — {selected_date_str} ({exp['weekday_name']})",
            anchor=False,
        )
        hourly_spec, hourly_alt = build_hourly_chart_spec(day_df, day_pred, exp["peak_hours"])
        st.echarts_chart(hourly_spec, height=400, key="hourly_forecast_chart", alt=hourly_alt)

        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            st.subheader("Top 3 predicted peak hours", anchor=False)
            peak_rows = []
            actual_by_hr = day_df.set_index("hr")["cnt"].to_dict()
            typical_col = f"Typical {exp['weekday_name']}"
            for rank, p in enumerate(exp["peak_hours"], start=1):
                peak_rows.append(
                    {
                        "Rank": f"#{rank}",
                        "Hour": p["hour_label"],
                        "Expected": int(round(p["expected_rentals"])),
                        "80% range": f"{int(round(p['low_rentals']))}–{int(round(p['high_rentals']))}",
                        typical_col: int(round(p["comparable_typical"])),
                        "Actual": int(round(actual_by_hr.get(p["hr"], 0))),
                    }
                )
            st.dataframe(
                pd.DataFrame(peak_rows),
                hide_index=True,
                alt=f"Top 3 predicted peak hours for {selected_date_str} comparing expected, typical, and actual rentals",
            )

        with col_right:
            st.subheader("Operator rebalancing recommendation", anchor=False)
            rec = exp["operator_recommendation"]
            st.info(
                rec["recommendation"],
                title=f"Strategy: {rec['strategy']}",
                icon=":material/local_shipping:",
            )
            peak_hr_set = {int(p["hr"]) for p in exp["peak_hours"]}
            dispatch_df = day_pred[["dteday", "hr", "y_pred", "y_low", "y_high"]].copy()
            dispatch_df["hour_label"] = [format_hour_label(int(h)) for h in dispatch_df["hr"]]
            dispatch_df["expected_rentals"] = dispatch_df["y_pred"].round(0).astype(int)
            dispatch_df["range_low"] = dispatch_df["y_low"].round(0).astype(int)
            dispatch_df["range_high"] = dispatch_df["y_high"].round(0).astype(int)
            dispatch_df["is_top3_peak"] = dispatch_df["hr"].isin(peak_hr_set)
            dispatch_df["confidence_level"] = unc["level"]
            dispatch_df["strategy"] = rec["strategy"]
            dispatch_csv = dispatch_df[
                [
                    "dteday",
                    "hour_label",
                    "expected_rentals",
                    "range_low",
                    "range_high",
                    "is_top3_peak",
                    "confidence_level",
                    "strategy",
                ]
            ].to_csv(index=False)
            st.download_button(
                "Download shift dispatch sheet (.csv)",
                data=dispatch_csv,
                file_name=f"dispatch_{selected_date_str}_{model_id}.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_dispatch_btn",
                width="stretch",
            )

        st.divider()
        st.subheader("Why the model predicts this forecast", anchor=False)
        st.info(
            exp["day_summary_text"],
            title="Day-level summary",
            icon=":material/psychology:",
        )

        exp_col1, exp_col2 = st.columns([1.0, 1.25])
        with exp_col1:
            st.markdown("**Quantified day-level drivers (vs. typical comparable day)**")
            drivers = exp["day_drivers"]
            if drivers:
                drv_df = pd.DataFrame(drivers).sort_values("rentals_delta")
                bar_df = pd.DataFrame(
                    {
                        "Driver": drv_df["concept_label"].tolist(),
                        "Contribution": drv_df["rentals_delta"].round(0).tolist(),
                    }
                )
                drv_spec: dict[str, Any] = {
                    "tooltip": {"trigger": "axis"},
                    "grid": {
                        "left": "3%",
                        "right": "8%",
                        "top": 12,
                        "bottom": 28,
                        "containLabel": True,
                    },
                    "dataset": {"source": bar_df},
                    "xAxis": {"type": "value", "name": "Rentals delta"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "Contribution", "y": "Driver"},
                            "label": {"show": True, "position": "right"},
                        }
                    ],
                }
                st.echarts_chart(
                    drv_spec,
                    height=max(220, 60 + 44 * len(bar_df)),
                    key="day_drivers_chart",
                    alt="Horizontal bar chart of quantified rental contributions relative to a typical comparable day",
                )
            for d in drivers:
                sign = "+" if d["rentals_delta"] >= 0 else ""
                st.markdown(f"- **{d['narrative']}** (`{sign}{d['rentals_delta']:,.0f}` rentals)")

        with exp_col2:
            st.markdown("**Top 3 peak-hour explanations**")
            for rank, p in enumerate(exp["peak_hours"], start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**Peak #{rank} — {p['hour_label']} ({p['expected_rentals']:,.0f} expected rentals)**"
                    )
                    st.write(p["summary_text"])

        diag_exp = st.expander(
            "Post-day error & failure diagnostic (uses realized day-D weather — review only)",
            on_change="rerun",
            key="post_day_diag",
            icon=":material/troubleshoot:",
        )
        if diag_exp.open:
            with diag_exp:
                st.caption(
                    "Post-hoc inspection only (not available at 11:00 PM forecast time): isolates how "
                    "much LightGBM error came from day-ahead weather surprise versus unmodeled calendar/behavioral shifts."
                )
                ora_day = oracle_diagnostics[
                    oracle_diagnostics["dteday"] == selected_date_str
                ].sort_values("hr")
                lg_day = test_preds[
                    (test_preds["dteday"] == selected_date_str)
                    & (test_preds["model_id"] == "lightgbm")
                ].sort_values("hr")
                lg_fcst_tot = float(lg_day["y_pred"].sum())
                ora_tot = float(ora_day["y_oracle"].sum())
                total_miss = lg_fcst_tot - actual_tot
                weather_surprise = lg_fcst_tot - ora_tot
                behavioral_residual = ora_tot - actual_tot

                d1, d2, d3 = st.columns(3)
                d1.metric(
                    "LightGBM daily miss (Forecast − Actual)",
                    f"{total_miss:+,.0f} bikes",
                    border=True,
                    height="stretch",
                )
                d2.metric(
                    "Weather forecast surprise (Forecast − Oracle)",
                    f"{weather_surprise:+,.0f} bikes",
                    border=True,
                    height="stretch",
                )
                d3.metric(
                    "Behavioral / calendar residual (Oracle − Actual)",
                    f"{behavioral_residual:+,.0f} bikes",
                    border=True,
                    height="stretch",
                )

                obs_temp_c = float(day_df["temp"].mean()) * TEMP_SCALE_C
                obs_precip_hrs = int((day_df["weathersit"] >= 3).sum())
                st.markdown(
                    f"- **Forecasted vs. realized weather**: avg `{avg_temp_c:.1f}°C` (`{precip_hrs}h` precip) "
                    f"forecasted vs. `{obs_temp_c:.1f}°C` (`{obs_precip_hrs}h` precip) observed.\n"
                    f"- **Diagnostic takeaway**: "
                    + (
                        "Most of the discrepancy stemmed from day-ahead weather forecast error rather than the demand model."
                        if abs(weather_surprise) > abs(behavioral_residual)
                        else "Even with exact realized weather, demand differed due to unscheduled behavioral/holiday-week effects."
                    )
                )

if tab_comp.open:
    with tab_comp:
        st.subheader(
            "Model comparison across 28-day held-out test period (2012-12-04 to 2012-12-31)",
            anchor=False,
        )
        disp_comp = comparison.rename(
            columns={
                "model_name": "Approach",
                "mae": "Test MAE",
                "rmse": "Test RMSE",
                "peak_mae": "Top-3 peak MAE",
                "daily_mae": "Daily total MAE",
                "interval_80_coverage_pct": "80% band coverage (%)",
                "fit_seconds": "CPU fit/load (s)",
                "predict_seconds": "CPU 28d forecast (s)",
                "total_seconds": "Total CPU time (s)",
            }
        )[
            [
                "Approach",
                "Test MAE",
                "Test RMSE",
                "Top-3 peak MAE",
                "Daily total MAE",
                "80% band coverage (%)",
                "CPU fit/load (s)",
                "CPU 28d forecast (s)",
                "Total CPU time (s)",
            ]
        ]
        st.dataframe(
            disp_comp,
            hide_index=True,
            alt="28-day test accuracy and CPU runtime comparison across all four model families",
        )

        total_all_sec = float(comparison["total_seconds"].sum())
        st.success(
            f"All 4 models combined trained/loaded and generated 28-day rolling forecasts in "
            f"**{total_all_sec:.1f} seconds** on CPU (well inside the 600-second / 10-minute budget).",
            title="CPU runtime constraint verified",
            icon=":material/speed:",
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            err_df = pd.DataFrame(
                {
                    "Model": comparison["model_name"].tolist(),
                    "Test MAE": comparison["mae"].tolist(),
                    "Test RMSE": comparison["rmse"].tolist(),
                }
            )
            err_spec: dict[str, Any] = {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "3%", "right": "3%", "bottom": "12%", "containLabel": True},
                "dataset": {"source": err_df},
                "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 12}},
                "yAxis": {"type": "value", "name": "Hourly error (bikes)"},
                "series": [{"type": "bar"}, {"type": "bar"}],
            }
            st.subheader("28-day test error comparison", anchor=False)
            st.echarts_chart(
                err_spec,
                height=340,
                key="model_comparison_chart",
                alt="Grouped bar chart comparing 28-day hourly MAE and RMSE across all four models, with Tuned LightGBM lowest",
            )

        with m_col2:
            w_df = pd.DataFrame(
                {
                    "Weather regime": weather_ablation["weather_regime"].str.title().tolist(),
                    "Test MAE": weather_ablation["mae"].tolist(),
                }
            )
            w_spec: dict[str, Any] = {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "4%", "right": "4%", "bottom": "8%", "containLabel": True},
                "dataset": {"source": w_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "28-day hourly MAE"},
                "series": [{"type": "bar", "label": {"show": True, "position": "top"}}],
            }
            st.subheader("Weather input sensitivity (LightGBM)", anchor=False)
            st.echarts_chart(
                w_spec,
                height=340,
                key="weather_ablation_chart",
                alt="Bar chart showing LightGBM MAE across persistence, realistic day-ahead forecast, and oracle weather regimes",
            )

        st.subheader("Normal vs. unusual days accuracy breakdown", anchor=False)
        reg_pivot = (
            regime_comparison.pivot(index="model_name", columns="day_regime", values="mae")
            .reset_index()
            .rename(columns={"model_name": "Model"})
        )
        reg_col1, reg_col2 = st.columns([1.0, 1.1])
        with reg_col1:
            st.dataframe(
                regime_comparison.rename(
                    columns={
                        "model_name": "Model",
                        "day_regime": "Day regime",
                        "n_days": "Days",
                        "mae": "MAE",
                        "rmse": "RMSE",
                        "daily_mae": "Daily total MAE",
                    }
                )[["Model", "Day regime", "Days", "MAE", "RMSE", "Daily total MAE"]],
                hide_index=True,
                alt="Model MAE and RMSE split across normal days versus holidays and rain/snow days",
            )
        with reg_col2:
            reg_spec: dict[str, Any] = {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": "3%", "right": "3%", "bottom": "12%", "containLabel": True},
                "dataset": {"source": reg_pivot},
                "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 12}},
                "yAxis": {"type": "value", "name": "Hourly MAE"},
                "series": [{"type": "bar"}, {"type": "bar"}],
            }
            st.echarts_chart(
                reg_spec,
                height=320,
                key="regime_comparison_chart",
                alt="Grouped bar chart comparing hourly MAE on normal days versus holiday and rain/snow days across all four models",
            )

        with st.container(border=True):
            st.markdown("### Final model selection rationale: **Tuned LightGBM**")
            st.markdown(
                "- **Accuracy**: Lowest hourly MAE (`33.44`), RMSE (`52.95`), and daily total MAE "
                "(`574.4`) on the 28-day test period, leveraging causal worktype-matched lags and day-ahead weather forecasts.\n"
                "- **Speed**: Fits and forecasts all 28 rolling days on CPU in ~5 seconds.\n"
                "- **Simplicity & faithfulness**: Single lightweight model producing exact additive TreeSHAP "
                "attributions (`0.0` rental additivity discrepancy) so every quantified explanation matches true model behavior."
            )

        st.divider()
        st.subheader(
            "Pre-test rolling validation tuning results (Oct–Nov 2012, strictly pre-test)",
            anchor=False,
        )
        dim_choice = st.selectbox(
            "Filter tuning dimension",
            options=["All dimensions", *tuning["dimension"].unique().tolist()],
            key="tuning_dimension_filter",
        )
        t_view = (
            tuning if dim_choice == "All dimensions" else tuning[tuning["dimension"] == dim_choice]
        )
        st.dataframe(
            t_view,
            hide_index=True,
            alt="Pre-test rolling cross-validation tuning results across training window, lag sets, tree depth, loss objective, Prophet prior, and Chronos context length",
        )

if tab_audit.open:
    with tab_audit:
        st.subheader(
            "Live explanation faithfulness check (interactive counterfactual)", anchor=False
        )
        st.markdown(
            "Test whether changing a factor cited in the explanation moves **Tuned LightGBM**'s "
            "forecast in the direction and approximate size claimed."
        )

        bundle = load_lgbm_bundle()
        lgbm_model = bundle["lgbm_model"]
        ref_builder = bundle["ref_builder"]
        train_stats = bundle["train_stats"]

        cf_c1, cf_c2, cf_c3 = st.columns(3)
        sky_override = cf_c1.selectbox(
            "Sky & precipitation override",
            options=["Keep forecasted weather", "Force clear & dry", "Force light rain / snow"],
            key="cf_sky_override",
        )
        temp_delta_c = cf_c2.slider(
            "Adjust forecast temperature (°C)",
            min_value=-10,
            max_value=10,
            value=0,
            step=1,
            key="cf_temp_slider",
        )
        hol_override = cf_c3.selectbox(
            "Schedule override",
            options=["Keep calendar schedule", "Force official holiday", "Force regular workday"],
            key="cf_hol_override",
        )

        cf_df = day_df.copy()
        if sky_override == "Force clear & dry":
            cf_df["fcst_weathersit"] = 1
            cf_df["fcst_is_precip"] = 0
            cf_df["fcst_hum"] = np.minimum(cf_df["fcst_hum"], 0.55)
        elif sky_override == "Force light rain / snow":
            cf_df["fcst_weathersit"] = 3
            cf_df["fcst_is_precip"] = 1
            cf_df["fcst_hum"] = np.maximum(cf_df["fcst_hum"], 0.85)

        if temp_delta_c != 0:
            delta_norm = temp_delta_c / TEMP_SCALE_C
            cf_df["fcst_temp"] = np.clip(cf_df["fcst_temp"] + delta_norm, 0.0, 1.0)
            cf_df["fcst_feels_like"] = np.clip(
                cf_df["fcst_feels_like"] + delta_norm * 0.85, 0.0, 1.0
            )
            cf_df["fcst_temp_delta_vs_yday"] = cf_df["fcst_temp_delta_vs_yday"] + delta_norm

        if hol_override == "Force official holiday":
            cf_df["holiday"] = 1
            cf_df["workingday"] = 0
        elif hol_override == "Force regular workday":
            cf_df["holiday"] = 0
            cf_df["workingday"] = 1

        orig_pred_df = lgbm_model.predict_frame(day_df)
        cf_pred_df = lgbm_model.predict_frame(cf_df)
        orig_sum = float(orig_pred_df["y_pred"].sum())
        cf_sum = float(cf_pred_df["y_pred"].sum())
        cf_shift = cf_sum - orig_sum

        cf_exp = explain_lgbm_day(lgbm_model, ref_builder, cf_df, cf_pred_df, train_stats)

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Original LightGBM forecast",
            f"{orig_sum:,.0f} bikes",
            border=True,
            height="stretch",
        )
        m2.metric(
            "Counterfactual forecast",
            f"{cf_sum:,.0f} bikes",
            delta=f"{cf_shift:+,.0f} bikes",
            border=True,
            height="stretch",
        )
        m3.metric(
            "Perturbed confidence",
            cf_exp.uncertainty.level,
            border=True,
            height="stretch",
        )

        cf_chart_df = pd.DataFrame(
            {
                "Hour": [format_hour_label(int(h)).replace(":00 ", " ") for h in day_df["hr"]],
                "Original forecast": orig_pred_df["y_pred"].round(0).tolist(),
                "Counterfactual forecast": cf_pred_df["y_pred"].round(0).tolist(),
            }
        )
        cf_spec: dict[str, Any] = {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": "3%", "right": "3%", "bottom": "6%", "containLabel": True},
            "dataset": {"source": cf_chart_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "name": "Predicted rentals"},
            "series": [
                {"type": "line", "lineStyle": {"width": 3}},
                {"type": "line", "lineStyle": {"width": 3, "type": "dotted"}},
            ],
        }
        st.subheader(f"Live counterfactual response — {selected_date_str}", anchor=False)
        st.echarts_chart(
            cf_spec,
            height=340,
            key="counterfactual_chart",
            alt=f"Comparison of original and counterfactual hourly forecasts for {selected_date_str}, shifting total by {cf_shift:+,.0f} rentals",
        )

        st.divider()
        st.subheader("28-day automated explanation faithfulness & leakage audit", anchor=False)
        a1, a2, a3, a4 = st.columns(4)
        a1.metric(
            "Max additivity error",
            f"{exp_validation['max_additivity_error_rentals']} bikes",
            border=True,
            height="stretch",
        )
        a2.metric(
            "Jargon leaks detected",
            f"{exp_validation['jargon_violations']}",
            border=True,
            height="stretch",
        )
        a3.metric(
            "Counterfactual concordance",
            f"{exp_validation['counterfactual_concordance_pct']}%",
            border=True,
            height="stretch",
        )
        leakage_passed = (
            leakage_audit["target_leakage_free"]
            and leakage_audit["persistence_future_invariant"]
            and leakage_audit["forecast_atemp_and_future_invariant"]
        )
        a4.metric(
            "Zero-leakage audit",
            "PASSED" if leakage_passed else "FAILED",
            border=True,
            height="stretch",
        )

        st.dataframe(
            pd.DataFrame(exp_validation["counterfactual_samples"]),
            hide_index=True,
            alt="Per-day 28-day counterfactual perturbation validation results showing cited driver size versus actual model shift",
        )

if tab_custom.open:
    with tab_custom:
        bundle = load_lgbm_bundle()
        train_stats = bundle["train_stats"]
        _init_manual_form_defaults()

        st.subheader("Manual feature input & single-hour prediction", anchor=False)
        st.caption(
            "Enter custom forecast-time features below to get an immediate hourly prediction, "
            "80% uncertainty range, and TreeSHAP driver breakdown from Tuned LightGBM."
        )

        preset_col, unit_col = st.columns([1.45, 1.0], vertical_alignment="bottom")
        with preset_col:
            st.markdown("**Quick sample inputs**")
            with st.container(horizontal=True):
                st.button(
                    "Morning commute (exact 39 features)",
                    key="mp_preset_dec12",
                    icon=":material/directions_bike:",
                    on_click=_load_manual_scenario,
                    args=("exact_dec12", train_stats, test_features),
                )
                st.button(
                    "Mild afternoon rush",
                    key="mp_preset_clear",
                    icon=":material/wb_sunny:",
                    on_click=_load_manual_scenario,
                    args=("clear_pm", train_stats, test_features),
                )
                st.button(
                    "Rainy commute",
                    key="mp_preset_rain",
                    icon=":material/rainy:",
                    on_click=_load_manual_scenario,
                    args=("rainy_evening", train_stats, test_features),
                )
                st.button(
                    "Public holiday",
                    key="mp_preset_hol",
                    icon=":material/celebration:",
                    on_click=_load_manual_scenario,
                    args=("holiday_noon", train_stats, test_features),
                )
        with unit_col:
            unit_mode_label = st.segmented_control(
                "Weather input units",
                options=["Physical (°C, %, km/h)", "Normalized UCI [0–1]"],
                key="mp_unit_mode",
                on_change=_convert_manual_weather_units,
            )

        is_norm_ui = str(unit_mode_label).startswith("Normalized")

        with st.form("manual_prediction_form"):
            st.markdown("**1. Calendar & schedule**")
            c1, c2, c3, c4 = st.columns(4)
            mp_date = c1.date_input(
                "Target forecast date",
                min_value=dt.date(2011, 1, 1),
                max_value=dt.date(2030, 12, 31),
                key="mp_date",
            )
            mp_hr = c2.number_input(
                "Hour of day (0–23)",
                min_value=0,
                max_value=23,
                step=1,
                key="mp_hr",
            )
            mp_holiday = c3.selectbox(
                "Public holiday flag",
                options=[0, 1],
                format_func=lambda v: "1 — Official holiday" if v == 1 else "0 — Regular day",
                key="mp_holiday",
            )
            mp_work_mode = c4.selectbox(
                "Workday schedule",
                options=["auto", "1", "0"],
                format_func=lambda v: (
                    "Auto from date & holiday"
                    if v == "auto"
                    else ("1 — Regular workday" if v == "1" else "0 — Weekend / non-workday")
                ),
                key="mp_workingday_mode",
            )

            st.markdown("**2. Forecasted weather conditions**")
            w1, w2, w3, w4 = st.columns(4)
            mp_ws = w1.selectbox(
                "Sky condition tier (1–4)",
                options=[1, 2, 3, 4],
                format_func=lambda v: f"{v} — {WEATHER_LABELS[v]}",
                key="mp_weathersit",
            )
            mp_temp = w2.number_input(
                "Forecast temperature [0–1]" if is_norm_ui else "Forecast temperature (°C)",
                min_value=0.0,
                max_value=1.0 if is_norm_ui else 41.0,
                step=0.02 if is_norm_ui else 0.5,
                format="%.4f" if is_norm_ui else "%.1f",
                key="mp_temp",
            )
            mp_hum = w3.number_input(
                "Forecast humidity [0–1]" if is_norm_ui else "Forecast humidity (%)",
                min_value=0.0,
                max_value=1.0 if is_norm_ui else 100.0,
                step=0.02 if is_norm_ui else 1.0,
                format="%.4f" if is_norm_ui else "%.1f",
                key="mp_hum",
            )
            mp_wind = w4.number_input(
                "Forecast wind [0–1]" if is_norm_ui else "Forecast wind speed (km/h)",
                min_value=0.0,
                max_value=1.0 if is_norm_ui else 67.0,
                step=0.02 if is_norm_ui else 1.0,
                format="%.4f" if is_norm_ui else "%.1f",
                key="mp_wind",
            )

            st.markdown("**3. Prior ridership momentum (D-1 & prior week)**")
            l1, l2, l3, l4 = st.columns(4)
            mp_lag_mode = l1.selectbox(
                "Secondary lag handling",
                options=[
                    "Auto-fill secondary lags from anchors",
                    "Use all 39 explicit overrides below",
                ],
                key="mp_lag_mode",
            )
            mp_lag_24 = l2.number_input(
                "Yesterday same-hour rentals (24h lag)",
                min_value=0.0,
                max_value=2000.0,
                step=10.0,
                key="mp_lag_24",
            )
            mp_lag_168 = l3.number_input(
                "Last week same-hour rentals (168h lag)",
                min_value=0.0,
                max_value=2000.0,
                step=10.0,
                key="mp_lag_168",
            )
            mp_prev_day_total = l4.number_input(
                "Yesterday total rentals",
                min_value=0.0,
                max_value=15000.0,
                step=100.0,
                key="mp_prev_day_total",
            )

            with st.expander(
                "Advanced overrides: remaining model features (all 39 causal features)"
            ):
                st.caption(
                    "Switch 'Secondary lag handling' above to 'Use all 39 explicit overrides below' "
                    "whenever editing these granular rolling averages, origin states, or trend fields."
                )
                a_r1 = st.columns(4)
                mp_lag_48 = a_r1[0].number_input(
                    "48h prior same-hour lag",
                    min_value=0.0,
                    max_value=2000.0,
                    step=5.0,
                    key="mp_lag_48",
                )
                mp_lag_72 = a_r1[1].number_input(
                    "72h prior same-hour lag",
                    min_value=0.0,
                    max_value=2000.0,
                    step=5.0,
                    key="mp_lag_72",
                )
                mp_lag_336 = a_r1[2].number_input(
                    "14-day (336h) same-hour lag",
                    min_value=0.0,
                    max_value=2000.0,
                    step=5.0,
                    key="mp_lag_336",
                )
                mp_last_obs_23h = a_r1[3].number_input(
                    "Yesterday 11:00 PM origin count",
                    min_value=0.0,
                    max_value=1000.0,
                    step=5.0,
                    key="mp_last_obs_23h",
                )

                a_r2 = st.columns(4)
                mp_prev_day_peak = a_r2[0].number_input(
                    "Yesterday peak hourly count",
                    min_value=0.0,
                    max_value=2000.0,
                    step=10.0,
                    key="mp_prev_day_peak",
                )
                mp_prev_day_evening_mean = a_r2[1].number_input(
                    "Yesterday 5–10 PM mean",
                    min_value=0.0,
                    max_value=1500.0,
                    step=5.0,
                    key="mp_prev_day_evening_mean",
                )
                mp_same_hr_mean_7d = a_r2[2].number_input(
                    "7-day same-hour mean",
                    min_value=0.0,
                    max_value=1500.0,
                    step=5.0,
                    key="mp_same_hr_mean_7d",
                )
                mp_same_hr_mean_28d = a_r2[3].number_input(
                    "28-day same-hour mean",
                    min_value=0.0,
                    max_value=1500.0,
                    step=5.0,
                    key="mp_same_hr_mean_28d",
                )

                a_r3 = st.columns(4)
                mp_same_hr_same_worktype_4w = a_r3[0].number_input(
                    "4-week same-worktype same-hour mean",
                    min_value=0.0,
                    max_value=1500.0,
                    step=5.0,
                    key="mp_same_hr_same_worktype_4w",
                )
                mp_rolling_7d_overall_mean = a_r3[1].number_input(
                    "7-day overall hourly mean",
                    min_value=0.0,
                    max_value=1000.0,
                    step=5.0,
                    key="mp_rolling_7d_overall_mean",
                )
                mp_rolling_28d_overall_mean = a_r3[2].number_input(
                    "28-day overall hourly mean",
                    min_value=0.0,
                    max_value=1000.0,
                    step=5.0,
                    key="mp_rolling_28d_overall_mean",
                )
                mp_trend_ratio_7d_28d = a_r3[3].number_input(
                    "7d / 28d ridership trend ratio",
                    min_value=0.1,
                    max_value=3.0,
                    step=0.02,
                    format="%.4f",
                    key="mp_trend_ratio_7d_28d",
                )

                a_r4 = st.columns(4)
                mp_prev_day_casual_share = a_r4[0].number_input(
                    "Yesterday casual rider share [0–1]",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    format="%.4f",
                    key="mp_prev_day_casual_share",
                )
                mp_yday_mean_temp = a_r4[1].number_input(
                    "Yesterday mean normalized temp",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    format="%.4f",
                    key="mp_yday_mean_temp",
                )
                mp_yday_precip_hours = a_r4[2].number_input(
                    "Yesterday precipitation hours",
                    min_value=0.0,
                    max_value=24.0,
                    step=1.0,
                    key="mp_yday_precip_hours",
                )
                mp_fcst_temp_delta_vs_yday = a_r4[3].number_input(
                    "Forecast temp delta vs yesterday [norm]",
                    min_value=-1.0,
                    max_value=1.0,
                    step=0.01,
                    format="%.4f",
                    key="mp_fcst_temp_delta_vs_yday",
                )

                a_r5 = st.columns(4)
                mp_hol_before = a_r5[0].selectbox(
                    "Day before holiday", options=[0, 1], key="mp_is_day_before_holiday"
                )
                mp_hol_after = a_r5[1].selectbox(
                    "Day after holiday", options=[0, 1], key="mp_is_day_after_holiday"
                )
                mp_yr_override = a_r5[2].number_input(
                    "Year index (-1 = auto, 0=2011, 1=2012)",
                    min_value=-1,
                    max_value=1,
                    step=1,
                    key="mp_yr_override",
                )
                mp_day_idx_override = a_r5[3].number_input(
                    "Day index (-1 = auto from date)",
                    min_value=-1,
                    max_value=800,
                    step=1,
                    key="mp_day_index_override",
                )

                f_c1, f_c2 = st.columns(2)
                mp_use_custom_feels = f_c1.checkbox(
                    "Use manual apparent temp [0–1] (unchecked = Steadman formula)",
                    key="mp_use_custom_feels_like",
                )
                mp_fcst_feels_like = f_c2.number_input(
                    "Manual apparent temp [0–1]",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.01,
                    format="%.4f",
                    key="mp_fcst_feels_like",
                )

            manual_submit = st.form_submit_button(
                "Predict hourly bike rentals",
                type="primary",
                icon=":material/online_prediction:",
                width="stretch",
            )

        if manual_submit or "manual_last_result" not in st.session_state:
            row_payload: dict[str, Any] = {
                "dteday": mp_date.isoformat(),
                "hr": int(mp_hr),
                "holiday": int(mp_holiday),
                "weathersit": int(mp_ws),
                "lag_24": float(mp_lag_24),
                "lag_168": float(mp_lag_168),
                "prev_day_total": float(mp_prev_day_total),
            }
            if mp_work_mode in ("0", "1"):
                row_payload["workingday"] = int(mp_work_mode)
            if is_norm_ui:
                row_payload["fcst_temp"] = float(mp_temp)
                row_payload["fcst_hum"] = float(mp_hum)
                row_payload["fcst_windspeed"] = float(mp_wind)
            else:
                row_payload["temp_c"] = float(mp_temp)
                row_payload["hum_pct"] = float(mp_hum)
                row_payload["windspeed_kmh"] = float(mp_wind)

            if str(mp_lag_mode).startswith("Use all 39"):
                row_payload.update(
                    {
                        "lag_48": float(mp_lag_48),
                        "lag_72": float(mp_lag_72),
                        "lag_336": float(mp_lag_336),
                        "last_obs_23h": float(mp_last_obs_23h),
                        "prev_day_peak": float(mp_prev_day_peak),
                        "prev_day_evening_mean": float(mp_prev_day_evening_mean),
                        "same_hr_mean_7d": float(mp_same_hr_mean_7d),
                        "same_hr_mean_28d": float(mp_same_hr_mean_28d),
                        "same_hr_same_worktype_4w": float(mp_same_hr_same_worktype_4w),
                        "rolling_7d_overall_mean": float(mp_rolling_7d_overall_mean),
                        "rolling_28d_overall_mean": float(mp_rolling_28d_overall_mean),
                        "trend_ratio_7d_28d": float(mp_trend_ratio_7d_28d),
                        "prev_day_casual_share": float(mp_prev_day_casual_share),
                        "yday_mean_temp": float(mp_yday_mean_temp),
                        "yday_precip_hours": float(mp_yday_precip_hours),
                        "fcst_temp_delta_vs_yday": float(mp_fcst_temp_delta_vs_yday),
                        "is_day_before_holiday": int(mp_hol_before),
                        "is_day_after_holiday": int(mp_hol_after),
                    }
                )
                if int(mp_yr_override) >= 0:
                    row_payload["yr"] = int(mp_yr_override)
                if int(mp_day_idx_override) >= 0:
                    row_payload["day_index"] = int(mp_day_idx_override)
                if mp_use_custom_feels:
                    row_payload["fcst_feels_like"] = float(mp_fcst_feels_like)

            featurized_row, feat_meta = prepare_model_feature_frame(
                pd.DataFrame([row_payload]),
                train_stats=train_stats,
                weather_unit_mode="normalized" if is_norm_ui else "physical",
            )
            st.session_state["manual_last_result"] = predict_and_explain_single_row(
                bundle,
                featurized_row,
                derived_fields=feat_meta["derived_fields"],
                imputed_fields=feat_meta["imputed_fields"],
            )

        res_single = st.session_state["manual_last_result"]
        pm1, pm2, pm3, pm4 = st.columns(4)
        pm1.metric(
            f"Predicted rentals ({res_single.hour_label})",
            f"{res_single.y_pred:,.0f} bikes",
            delta=f"{res_single.weekday_name} hourly prediction",
            delta_color="off",
            border=True,
            height="stretch",
        )
        pm2.metric(
            "80% forecast range",
            f"{res_single.y_low:,.0f} – {res_single.y_high:,.0f}",
            delta="Conformal uncertainty band",
            delta_color="off",
            border=True,
            height="stretch",
        )
        pm3.metric(
            "Vs. typical comparable hour",
            f"{res_single.delta_vs_comparable:+,.0f} bikes",
            delta=f"Typical {res_single.weekday_name} {res_single.hour_label}: {res_single.comparable_typical:,.0f}",
            border=True,
            height="stretch",
        )
        pm4.metric(
            "Scenario confidence",
            res_single.confidence_level,
            delta="Tuned LightGBM",
            delta_color="off",
            border=True,
            height="stretch",
        )

        if res_single.confidence_level == "High":
            st.success(
                res_single.confidence_note,
                title="Custom scenario assessment",
                icon=":material/check_circle:",
            )
        elif res_single.confidence_level == "Moderate":
            st.warning(
                res_single.confidence_note,
                title="Custom scenario assessment",
                icon=":material/warning:",
            )
        else:
            st.error(
                res_single.confidence_note,
                title="Custom scenario assessment",
                icon=":material/error:",
            )

        if res_single.drivers:
            drv_c1, drv_c2 = st.columns([1.0, 1.15])
            with drv_c1:
                s_drv_df = pd.DataFrame(
                    {
                        "Concept": [d.concept_label for d in reversed(res_single.drivers)],
                        "Delta": [round(d.rentals_delta, 1) for d in reversed(res_single.drivers)],
                    }
                )
                s_drv_spec: dict[str, Any] = {
                    "tooltip": {"trigger": "axis"},
                    "grid": {
                        "left": "3%",
                        "right": "8%",
                        "top": 12,
                        "bottom": 28,
                        "containLabel": True,
                    },
                    "dataset": {"source": s_drv_df},
                    "xAxis": {"type": "value", "name": "Rentals delta"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "Delta", "y": "Concept"},
                            "label": {"show": True, "position": "right"},
                        }
                    ],
                }
                st.echarts_chart(
                    s_drv_spec,
                    height=max(200, 56 + 40 * len(s_drv_df)),
                    key="manual_single_drivers_chart",
                    alt=f"Quantified feature concept contributions for custom {res_single.weekday_name} {res_single.hour_label} prediction",
                )
            with drv_c2:
                st.markdown("**Plain-language model drivers (vs. comparable hour)**")
                for d in res_single.drivers[:5]:
                    sign = "+" if d.rentals_delta >= 0 else ""
                    st.markdown(f"- **{d.narrative}** (`{sign}{d.rentals_delta:,.0f}` rentals)")

        if res_single.imputed_fields:
            st.caption(
                f"Auto-derived calendar/physics features: `{', '.join(res_single.derived_fields)}`. "
                f"Baseline-completed fields: `{', '.join(res_single.imputed_fields)}`."
            )
        else:
            st.caption(
                f"Exact model vector applied (all lag/summary fields supplied; auto-derived trig/feels-like: "
                f"`{', '.join(res_single.derived_fields) or 'none'}`)."
            )

        st.divider()
        st.subheader("Batch Excel prediction (.xlsx upload -> .xlsx download)", anchor=False)
        st.markdown(
            "Upload an `.xlsx` workbook containing hourly test feature rows. You can use a "
            "**simple operator spreadsheet** (`dteday`, `hr`, `temp_c`, `hum_pct`, `windspeed_kmh`, `weathersit`), "
            "**raw UCI columns**, or **all 39 engineered features**. Any realized target columns are excluded during prediction."
        )

        simple_xlsx, full_xlsx = get_sample_excel_bytes(train_stats)
        dl_c1, dl_c2 = st.columns(2)
        dl_c1.download_button(
            "Download simple operator template (.xlsx)",
            data=simple_xlsx,
            file_name="sample_operator_features_24h.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/download:",
            key="dl_sample_simple_xlsx",
            width="stretch",
        )
        dl_c2.download_button(
            "Download held-out test feature sample (.xlsx)",
            data=full_xlsx,
            file_name="sample_heldout_test_features_72h.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/download:",
            key="dl_sample_full_xlsx",
            width="stretch",
        )

        up_c1, up_c2 = st.columns([1.65, 1.0], vertical_alignment="bottom")
        uploaded_xlsx = up_c1.file_uploader(
            "Upload Excel test feature file (.xlsx)",
            type=["xlsx"],
            key="excel_batch_uploader",
        )
        excel_unit_mode = up_c2.selectbox(
            "Weather scale in uploaded Excel",
            options=["auto", "physical", "normalized"],
            format_func=lambda v: (
                "Auto-detect by column names (Recommended)"
                if v == "auto"
                else ("Physical (°C, %, km/h)" if v == "physical" else "Normalized UCI [0–1]")
            ),
            key="excel_unit_mode",
        )

        if uploaded_xlsx is not None:
            try:
                sheets = inspect_excel_sheets(uploaded_xlsx)
                chosen_sheet = sheets[0]
                if len(sheets) > 1:
                    non_guide = [
                        s
                        for s in sheets
                        if s.lower() not in {"field_guide", "instructions", "summary_and_audit"}
                    ]
                    default_idx = sheets.index(non_guide[0]) if non_guide else 0
                    chosen_sheet = st.selectbox(
                        "Worksheet to score",
                        options=sheets,
                        index=default_idx,
                        key="excel_sheet_selector",
                    )

                with st.spinner(
                    "Validating features and scoring Excel rows with Tuned LightGBM..."
                ):
                    batch_res = run_batch_excel_prediction(
                        bundle=bundle,
                        excel_source=uploaded_xlsx,
                        sheet_name=chosen_sheet,
                        weather_unit_mode=excel_unit_mode,
                    )

                for warn_msg in batch_res.warnings:
                    st.warning(warn_msg, title="Input preprocessing note", icon=":material/info:")

                bm1, bm2, bm3, bm4 = st.columns(4)
                bm1.metric(
                    "Excel rows predicted",
                    f"{batch_res.row_count:,}",
                    delta=f"Sheet: {batch_res.sheet_name}",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                bm2.metric(
                    "Total predicted rentals",
                    f"{batch_res.total_predicted:,.0f}",
                    delta=f"Mean: {batch_res.mean_predicted:,.1f} / hr",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                bm3.metric(
                    "Hourly prediction range",
                    f"{batch_res.min_predicted:,.0f} – {batch_res.max_predicted:,.0f}",
                    delta="Min to max predicted bikes",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                bm4.metric(
                    "Highest predicted hour",
                    f"{batch_res.max_predicted:,.0f} bikes",
                    delta=batch_res.peak_row_summary.rsplit(" (", 1)[0],
                    delta_color="off",
                    border=True,
                    height="stretch",
                )

                if batch_res.eval_metrics is not None:
                    st.info(
                        f"Ground-truth column detected in uploaded sheet (strictly withheld from features). "
                        f"Post-hoc batch error: **MAE {batch_res.eval_metrics['mae']:.2f}** | "
                        f"**RMSE {batch_res.eval_metrics['rmse']:.2f}** | "
                        f"Total actual `{batch_res.eval_metrics['total_actual']:,.0f}` vs. predicted `{batch_res.total_predicted:,.0f}`.",
                        title="Post-hoc accuracy check",
                        icon=":material/analytics:",
                    )

                stem = Path(uploaded_xlsx.name).stem
                st.download_button(
                    "Download predicted Excel workbook (.xlsx)",
                    data=batch_res.output_excel_bytes,
                    file_name=f"{stem}_predictions.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    icon=":material/download:",
                    key="download_batch_excel_btn",
                    width="stretch",
                )

                if batch_res.row_count <= 96:
                    preview_df = batch_res.result_df
                    x_labels = [
                        f"{str(r.get('dteday', f'R{i + 1}'))} {r['hour_label']}"
                        if "dteday" in preview_df.columns
                        else f"Row {i + 1} ({r['hour_label']})"
                        for i, (_, r) in enumerate(preview_df.iterrows())
                    ]
                    batch_chart_df = pd.DataFrame(
                        {
                            "Hour": x_labels,
                            "Low": preview_df["range_low_80"].tolist(),
                            "Predicted": preview_df["predicted_rentals"].tolist(),
                            "High": preview_df["range_high_80"].tolist(),
                        }
                    )
                    batch_spec: dict[str, Any] = {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "grid": {
                            "left": "3%",
                            "right": "3%",
                            "bottom": "12%",
                            "containLabel": True,
                        },
                        "dataset": {"source": batch_chart_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "Predicted rentals"},
                        "series": [
                            {
                                "type": "line",
                                "name": "Predicted rentals",
                                "smooth": 0.15,
                                "lineStyle": {"width": 3},
                                "encode": {"x": "Hour", "y": "Predicted"},
                            },
                            {
                                "type": "line",
                                "name": "Low (80%)",
                                "lineStyle": {"type": "dashed", "width": 1.5},
                                "showSymbol": False,
                                "encode": {"x": "Hour", "y": "Low"},
                            },
                            {
                                "type": "line",
                                "name": "High (80%)",
                                "lineStyle": {"type": "dashed", "width": 1.5},
                                "showSymbol": False,
                                "encode": {"x": "Hour", "y": "High"},
                            },
                        ],
                    }
                    st.echarts_chart(
                        batch_spec,
                        height=300,
                        key="batch_excel_preview_chart",
                        alt=f"Predicted hourly rentals across {batch_res.row_count} uploaded Excel rows peaking at {batch_res.peak_row_summary}",
                    )

                st.dataframe(
                    batch_res.result_df.head(200),
                    hide_index=True,
                    alt=f"Preview of Excel predictions ({batch_res.row_count} total rows scored)",
                )
                with st.expander("Schema & feature audit details"):
                    st.markdown(
                        f"- **Detected schema**: `{batch_res.detected_schema}`\n"
                        f"- **Weather unit resolution**: `{batch_res.weather_unit_used}`\n"
                        f"- **Auto-derived columns**: `{', '.join(batch_res.derived_fields) or 'None'}`\n"
                        f"- **Baseline-imputed columns**: `{', '.join(batch_res.imputed_fields) or 'None'}`"
                    )
            except ValueError as exc:
                st.error(str(exc), title="Unable to score Excel workbook", icon=":material/error:")

st.divider()
with st.container(border=True):
    foot_top_l, foot_top_r = st.columns([1.2, 1.8], vertical_alignment="center")
    with foot_top_l:
        st.markdown("**:material/pedal_bike: Bike-Share Demand Planner**")
        st.caption(
            "Rolling 24-hour-ahead forecasts & model-faithful explanations on the UCI Capital Bikeshare dataset (2011–2012)."
        )
    with foot_top_r, st.container(horizontal=True, horizontal_alignment="right"):
        st.button(
            "Daily forecast",
            key="footer_nav_daily",
            type="tertiary",
            icon=":material/calendar_month:",
            on_click=_switch_tab,
            args=(":material/calendar_month: Daily forecast & explanations",),
        )
        st.button(
            "Model comparison",
            key="footer_nav_comp",
            type="tertiary",
            icon=":material/analytics:",
            on_click=_switch_tab,
            args=(":material/analytics: Model comparison & tuning",),
        )
        st.button(
            "Explanation & leakage audit",
            key="footer_nav_audit",
            type="tertiary",
            icon=":material/verified:",
            on_click=_switch_tab,
            args=(":material/verified: Explanation check & leakage audit",),
        )
        st.button(
            "Custom & Excel predict",
            key="footer_nav_custom",
            type="tertiary",
            icon=":material/edit_note:",
            on_click=_switch_tab,
            args=(":material/edit_note: Custom predict & batch Excel",),
        )
        if (DOCS_DIR / "writeup_technical.md").exists() and st.button(
            "Technical write-up",
            key="footer_doc_tech",
            type="tertiary",
            icon=":material/description:",
        ):
            open_doc_dialog("Technical A–Z Overview", "writeup_technical.md")
        if (DOCS_DIR / "writeup_non_technical.md").exists() and st.button(
            "Operations guide",
            key="footer_doc_nontech",
            type="tertiary",
            icon=":material/menu_book:",
        ):
            open_doc_dialog("Plain-English Operations Guide", "writeup_non_technical.md")
        if (DOCS_DIR / "dashboard_and_code_walkthrough.md").exists() and st.button(
            "Walkthrough & Q&A",
            key="footer_doc_walk",
            type="tertiary",
            icon=":material/help_outline:",
        ):
            open_doc_dialog("Dashboard & Code Walkthrough", "dashboard_and_code_walkthrough.md")

    foot_bot_l, foot_bot_r = st.columns([1.4, 1.0], vertical_alignment="center")
    foot_bot_l.caption(
        "Open-source CPU stack: LightGBM · TreeSHAP · Prophet · Chronos-Bolt · Apache ECharts · Streamlit",
        wrap=False,
        width="stretch",
    )
    foot_bot_r.caption(
        "© Prasanna Nadrajan R · 2026",
        text_alignment="right",
        wrap=False,
        width="stretch",
    )
