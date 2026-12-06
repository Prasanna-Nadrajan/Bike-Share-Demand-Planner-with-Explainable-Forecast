"""Actionable fleet rebalancing recommendations for bike-share operations staff."""

from __future__ import annotations

import pandas as pd

from src.config import WEATHER_SHORT_LABELS, format_hour_label
from src.uncertainty import UncertaintyAssessment


def generate_operator_recommendation(
    day_df: pd.DataFrame,
    day_pred_df: pd.DataFrame,
    uncertainty: UncertaintyAssessment,
) -> dict[str, str]:
    """Generate concise, shift-ready fleet rebalancing advice for the selected day."""
    merged = (
        day_df[["hr", "workingday", "holiday", "fcst_weathersit", "fcst_temp"]]
        .merge(day_pred_df[["hr", "y_pred"]], on="hr")
        .sort_values("hr")
    )

    total_pred = float(merged["y_pred"].sum())
    is_workday = int(merged["workingday"].iloc[0]) == 1 and int(merged["holiday"].iloc[0]) == 0
    precip_hours = int((merged["fcst_weathersit"] >= 3).sum())
    worst_ws = int(merged["fcst_weathersit"].max())

    am_window = merged[merged["hr"].between(6, 10)]
    mid_window = merged[merged["hr"].between(11, 15)]
    pm_window = merged[merged["hr"].between(16, 20)]

    am_peak_row = am_window.loc[am_window["y_pred"].idxmax()]
    mid_peak_row = mid_window.loc[mid_window["y_pred"].idxmax()]
    pm_peak_row = pm_window.loc[pm_window["y_pred"].idxmax()]

    am_hr, am_val = int(am_peak_row["hr"]), float(am_peak_row["y_pred"])
    mid_hr, mid_val = int(mid_peak_row["hr"]), float(mid_peak_row["y_pred"])
    pm_hr, pm_val = int(pm_peak_row["hr"]), float(pm_peak_row["y_pred"])

    overall_peak_row = merged.loc[merged["y_pred"].idxmax()]
    overall_hr, overall_val = int(overall_peak_row["hr"]), float(overall_peak_row["y_pred"])

    if total_pred < 1800 or precip_hours >= 8 or worst_ws == 4:
        strategy = "Low-Volume / Inclement Weather Standby"
        action = (
            f"Expected total volume is low ({total_pred:,.0f} bikes) under "
            f"{WEATHER_SHORT_LABELS.get(worst_ws, 'poor').lower()} conditions. "
            f"Scale back routine truck rebalancing runs and focus standby vans strictly on "
            f"major transit stations ahead of the {format_hour_label(overall_hr)} peak (~{overall_val:,.0f} bikes/hr)."
        )
    elif is_workday and am_val >= 0.55 * pm_val:
        am_prep_start = format_hour_label(max(0, am_hr - 2))
        am_prep_end = format_hour_label(max(0, am_hr - 1))
        mid_rebal_start = format_hour_label(13)
        mid_rebal_end = format_hour_label(max(14, pm_hr - 1))
        strategy = "Two-Wave Commuter Rebalancing"
        action = (
            f"Pre-stage bikes at residential and rail-feeder hubs between {am_prep_start} and "
            f"{am_prep_end} ahead of the {format_hour_label(am_hr)} morning commute (~{am_val:,.0f} rentals). "
            f"Then run reverse rebalancing from office corridors back toward residential/transit "
            f"docks between {mid_rebal_start} and {mid_rebal_end} before the "
            f"{format_hour_label(pm_hr)} evening rush (~{pm_val:,.0f} rentals)."
        )
    else:
        prep_end = format_hour_label(max(9, mid_hr - 1))
        strategy = "Single Midday Leisure & Shopping Wave"
        action = (
            f"Demand builds steadily into a broad afternoon peak around {format_hour_label(mid_hr)} "
            f"(~{mid_val:,.0f} rentals) with elevated activity through {format_hour_label(pm_hr)} "
            f"(~{pm_val:,.0f} rentals). Finish stocking parks, downtown dining, and waterfront "
            f"stations by {prep_end}, and leave docks open near major transit stops for late-day returns."
        )

    caution_notes: list[str] = []
    if 3 <= precip_hours < 8:
        rain_hrs = merged.loc[merged["fcst_weathersit"] >= 3, "hr"].tolist()
        first_r = format_hour_label(int(min(rain_hrs)))
        last_r = format_hour_label(int(max(rain_hrs)))
        caution_notes.append(
            f"Wet weather expected roughly {first_r}–{last_r}; keep extra fleet capacity near "
            f"covered transit stops rather than recreational parks."
        )
    if uncertainty.level == "Low":
        caution_notes.append(
            "Because confidence is Low today, hold one flexible float van and check 7:00–9:00 AM "
            "live dock utilization before committing afternoon redistribution."
        )
    elif uncertainty.level == "Moderate":
        caution_notes.append(
            "Confidence is Moderate—monitor morning turnout and adjust afternoon dock targets by ±15%."
        )

    return {
        "strategy": strategy,
        "recommendation": action + (" " + " ".join(caution_notes) if caution_notes else ""),
    }
