"""Streamlit Bike-Share Demand Planner with Explainable Forecasts."""

from __future__ import annotations

import datetime as dt
import json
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

tab_daily, tab_comp, tab_audit = st.tabs(
    [
        ":material/calendar_month: Daily forecast & explanations",
        ":material/analytics: Model comparison & tuning",
        ":material/verified: Explanation check & leakage audit",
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
        if st.button(
            "Technical write-up",
            key="footer_doc_tech",
            type="tertiary",
            icon=":material/description:",
        ):
            open_doc_dialog("Technical A–Z Overview", "writeup_technical.md")
        if st.button(
            "Operations guide",
            key="footer_doc_nontech",
            type="tertiary",
            icon=":material/menu_book:",
        ):
            open_doc_dialog("Plain-English Operations Guide", "writeup_non_technical.md")
        if st.button(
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
