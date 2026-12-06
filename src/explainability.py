"""Model-faithful plain-language explainability and counterfactual validation engine."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BANNED_TECHNICAL_TOKENS,
    HUM_SCALE_PCT,
    TEMP_SCALE_C,
    WEATHER_LABELS,
    WEEKDAY_NAMES,
    WINDSPEED_SCALE_KMH,
    format_hour_label,
)
from src.features import FEATURE_CONCEPT_MAP
from src.models.feature_gbdt import LightGBMForecaster
from src.uncertainty import UncertaintyAssessment, assess_day_uncertainty


@dataclass
class ConceptContribution:
    """Quantified plain-language contribution for a single driver concept."""

    concept_id: str
    concept_label: str
    rentals_delta: float
    narrative: str


@dataclass
class PeakHourExplanation:
    """Explanation for one of the day's top-3 predicted peak hours."""

    hr: int
    hour_label: str
    expected_rentals: float
    low_rentals: float
    high_rentals: float
    comparable_typical: float
    delta_vs_comparable: float
    within_day_lift: float
    drivers: list[ConceptContribution]
    summary_text: str


@dataclass
class DayExplanation:
    """Complete operator-ready explanation payload for a single forecast day."""

    dteday: str
    weekday_name: str
    model_name: str
    predicted_total: float
    actual_total: float | None
    comparable_day_total: float
    delta_vs_comparable: float
    uncertainty: UncertaintyAssessment
    day_drivers: list[ConceptContribution]
    day_summary_text: str
    peak_hours: list[PeakHourExplanation]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assert_no_technical_jargon(text: str) -> None:
    """Raise ValueError if raw dataset column or feature names leak into operator text."""
    for token in BANNED_TECHNICAL_TOKENS:
        if re.search(rf"\b{re.escape(token)}\b", text, flags=re.IGNORECASE):
            raise ValueError(f"Technical token {token!r} leaked into operator text: {text}")
    if re.search(r"\btemp\b", text, flags=re.IGNORECASE):
        raise ValueError(f"Technical token 'temp' leaked into operator text: {text}")


def _describe_concept(
    concept_id: str,
    delta: float,
    row_or_day: pd.DataFrame,
    ref_summary: dict[str, float],
) -> str:
    """Create crisp plain-language reason grounded in forecast-time conditions."""
    mean_temp_c = float(row_or_day["fcst_temp"].mean()) * TEMP_SCALE_C
    ref_temp_c = float(ref_summary.get("mean_temp_c", mean_temp_c))
    mean_hum_pct = float(row_or_day["fcst_hum"].mean()) * HUM_SCALE_PCT
    max_wind_kmh = float(row_or_day["fcst_windspeed"].max()) * WINDSPEED_SCALE_KMH
    worst_ws = int(row_or_day["fcst_weathersit"].max())
    precip_hrs = int((row_or_day["fcst_weathersit"] >= 3).sum())
    is_holiday = int(row_or_day["holiday"].max()) == 1
    is_hol_adj = (
        int(row_or_day.get("is_day_before_holiday", pd.Series([0])).max()) == 1
        or int(row_or_day.get("is_day_after_holiday", pd.Series([0])).max()) == 1
    )
    is_workday = int(row_or_day["workingday"].max()) == 1
    prev_total = float(row_or_day["prev_day_total"].iloc[0])

    if concept_id == "precipitation_sky":
        if precip_hrs > 0 or worst_ws >= 3:
            sky = WEATHER_LABELS.get(worst_ws, "Wet weather").lower()
            return f"Forecasted {sky} with {mean_hum_pct:.0f}% humidity"
        if delta >= 0:
            return f"Clear to mostly dry skies forecasted ({mean_hum_pct:.0f}% humidity)"
        return f"Cloudier or higher-humidity forecast ({mean_hum_pct:.0f}% humidity)"

    if concept_id == "temperature":
        if delta < 0:
            return (
                f"Cooler forecast ({mean_temp_c:.0f}°C vs ~{ref_temp_c:.0f}°C on comparable days)"
            )
        return f"Milder forecast ({mean_temp_c:.0f}°C vs ~{ref_temp_c:.0f}°C on comparable days)"

    if concept_id == "wind":
        if delta < 0:
            return f"Brisk winds forecasted (up to {max_wind_kmh:.0f} km/h)"
        return f"Calm wind outlook (max {max_wind_kmh:.0f} km/h)"

    if concept_id == "holiday_schedule":
        if is_holiday:
            return "Official public holiday replacing regular commuter travel"
        if is_hol_adj:
            return "Holiday-adjacent workday with lighter commuter turnout"
        return "Standard non-holiday schedule"

    if concept_id == "recent_demand":
        direction = "Higher" if delta >= 0 else "Lower"
        return (
            f"{direction} recent ridership momentum (yesterday saw {prev_total:,.0f} total rentals)"
        )

    if concept_id == "seasonal_trend":
        direction = "Stronger" if delta >= 0 else "Softer"
        return f"{direction} seasonal and year-over-year ridership baseline"

    if concept_id == "day_type":
        return "Workweek commute schedule" if is_workday else "Weekend leisure schedule"

    if concept_id == "time_of_day":
        return "Typical hourly commute/activity curve for this time of day"

    return FEATURE_CONCEPT_MAP.get(concept_id, (concept_id, concept_id))[1]


class ComparableReferenceBuilder:
    """Precomputes model-specific comparable-day reference attributions on training data."""

    def __init__(self, train_df: pd.DataFrame) -> None:
        # Use recent 2012 regular (non-holiday) pre-test days so typical comparisons match 2012 scale
        recent = train_df[train_df["yr"] == 1] if (train_df["yr"] == 1).any() else train_df
        self.ref_df: pd.DataFrame | None = (
            recent[recent["holiday"] == 0].copy().reset_index(drop=True)
        )
        self._weekday_temp_c: dict[int, float] = {
            int(wd): float(grp["fcst_temp"].mean()) * TEMP_SCALE_C
            for wd, grp in self.ref_df.groupby("weekday")
        }
        self._weekday_hr_temp_c: dict[tuple[int, int], float] = {
            (int(wd), int(hr)): float(grp["fcst_temp"].mean()) * TEMP_SCALE_C
            for (wd, hr), grp in self.ref_df.groupby(["weekday", "hr"])
        }
        self._global_temp_c: float = float(self.ref_df["fcst_temp"].mean()) * TEMP_SCALE_C
        self._lgbm_cache: dict[str, Any] | None = None

    def get_summary_by_weekday(self, weekday: int, hr: int | None = None) -> dict[str, float]:
        if hr is not None and (weekday, hr) in self._weekday_hr_temp_c:
            return {"mean_temp_c": self._weekday_hr_temp_c[(weekday, hr)]}
        return {"mean_temp_c": self._weekday_temp_c.get(weekday, self._global_temp_c)}

    def prepare_lgbm_reference(self, model: LightGBMForecaster) -> dict[str, Any]:
        """Compute TreeSHAP matrix for all comparable pre-test rows once."""
        assert self.ref_df is not None
        shap_vals, _base, z_pred, y_pred = model.raw_margin_and_shap(self.ref_df)
        self._lgbm_cache = {
            "shap": shap_vals.astype(np.float32),
            "z_pred": z_pred.astype(np.float32),
            "y_pred": y_pred.astype(np.float32),
            "weekday": self.ref_df["weekday"].to_numpy(dtype=np.int8),
            "hr": self.ref_df["hr"].to_numpy(dtype=np.int8),
            "feature_cols": model.feature_cols,
        }
        return self._lgbm_cache

    def shrink_for_serialization(self) -> None:
        """Drop raw reference rows after TreeSHAP cache is populated to keep artifact lightweight."""
        self.ref_df = None

    def lgbm_hourly_concept_deltas(
        self,
        model: LightGBMForecaster,
        day_df: pd.DataFrame,
        target_transform: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, dict[str, float]]]:
        """Return exact rental-unit concept deltas vs comparable (weekday, hr) reference.

        Uses exact Aumann-Shapley path scaling when target_transform is log1p/poisson so
        concept deltas sum exactly to (y_pred(D, h) - E_ref[y_pred(r)]).
        """
        if self._lgbm_cache is None:
            self.prepare_lgbm_reference(model)
        cache = self._lgbm_cache
        assert cache is not None

        day_sorted = day_df.sort_values("hr").reset_index(drop=True)
        weekday = int(day_sorted["weekday"].iloc[0])
        shap_day, _base, z_day, y_day = model.raw_margin_and_shap(day_sorted)

        n_hours = len(day_sorted)
        feature_cols: list[str] = cache["feature_cols"]
        n_feats = len(feature_cols)
        feat_deltas = np.zeros((n_hours, n_feats), dtype=float)
        comp_means = np.zeros(n_hours, dtype=float)

        for i in range(n_hours):
            hr_val = int(day_sorted["hr"].iloc[i])
            mask = (cache["weekday"] == weekday) & (cache["hr"] == hr_val)
            if not mask.any():
                mask = cache["hr"] == hr_val

            ref_shap = cache["shap"][mask]
            ref_z = cache["z_pred"][mask]
            ref_y = cache["y_pred"][mask]
            comp_means[i] = float(np.mean(ref_y))

            if target_transform == "none":
                # Raw count model: TreeSHAP is directly in bike rentals (adjust only if clipped at 0)
                raw_diff = shap_day[i] - ref_shap.mean(axis=0)
                raw_sum = float(raw_diff.sum())
                actual_diff = float(y_day[i] - comp_means[i])
                if abs(raw_sum) > 1e-6 and abs(raw_sum - actual_diff) > 1e-3:
                    feat_deltas[i] = raw_diff * (actual_diff / raw_sum)
                else:
                    feat_deltas[i] = raw_diff
            else:
                # Exact monotonic link bridge averaged over comparable reference rows
                dz = z_day[i] - ref_z  # shape (N_ref,)
                dy = y_day[i] - ref_y  # shape (N_ref,)
                dphi = shap_day[i][None, :] - ref_shap  # shape (N_ref, M)
                scale = np.where(np.abs(dz) > 1e-7, dy / np.where(np.abs(dz) > 1e-7, dz, 1.0), 0.0)
                deltas_all = dphi * scale[:, None]
                feat_deltas[i] = deltas_all.mean(axis=0)

        # Group features into semantic concepts per hour
        concept_deltas_by_hr: dict[int, dict[str, float]] = {}
        for i in range(n_hours):
            hr_val = int(day_sorted["hr"].iloc[i])
            c_map: dict[str, float] = {}
            for f_idx, col in enumerate(feature_cols):
                c_id, _ = FEATURE_CONCEPT_MAP[col]
                c_map[c_id] = c_map.get(c_id, 0.0) + float(feat_deltas[i, f_idx])
            concept_deltas_by_hr[hr_val] = c_map

        return y_day, comp_means, feat_deltas, concept_deltas_by_hr


def _lower_first_preserve_units(text: str) -> str:
    """Lowercase only the opening character so units like °C remain uppercase."""
    if not text:
        return text
    return text[0].lower() + text[1:]


def _sort_drivers_for_direction(
    drivers: list[ConceptContribution], net_delta: float
) -> list[ConceptContribution]:
    """Order drivers aligned with net_delta direction first, then by magnitude."""
    target_sign = 1.0 if net_delta >= 0 else -1.0
    return sorted(
        drivers,
        key=lambda d: (0 if d.rentals_delta * target_sign >= 0 else 1, -abs(d.rentals_delta)),
    )


def _format_signed_rentals(val: float) -> str:
    rounded = int(round(val))
    if rounded >= 0:
        return f"+{rounded:,}"
    return f"{rounded:,}"


def _concept_label(concept_id: str) -> str:
    for c_id, label in FEATURE_CONCEPT_MAP.values():
        if c_id == concept_id:
            return label
    return concept_id


def explain_lgbm_day(
    model: LightGBMForecaster,
    ref_builder: ComparableReferenceBuilder,
    day_df: pd.DataFrame,
    day_pred_df: pd.DataFrame,
    train_stats: dict[str, object],
) -> DayExplanation:
    """Generate model-faithful TreeSHAP comparable-day explanation for LightGBM."""
    day_sorted = day_df.sort_values("hr").reset_index(drop=True)
    pred_sorted = day_pred_df.sort_values("hr").reset_index(drop=True)

    dteday = str(day_sorted["dteday"].iloc[0])
    weekday = int(day_sorted["weekday"].iloc[0])
    weekday_name = WEEKDAY_NAMES[weekday]

    y_day, comp_means, _feat_deltas, concept_by_hr = ref_builder.lgbm_hourly_concept_deltas(
        model=model, day_df=day_sorted, target_transform=model.target_transform
    )
    # Use model's predicted vector aligned cleanly
    y_day = pred_sorted["y_pred"].to_numpy(dtype=float)
    pred_total = float(y_day.sum())
    comp_total = float(comp_means.sum())
    day_delta = pred_total - comp_total

    actual_total: float | None = None
    if "cnt" in day_sorted.columns:
        actual_total = float(day_sorted["cnt"].sum())

    # Aggregate concept deltas across all 24 hours for day-level drivers
    day_concept_totals: dict[str, float] = {}
    for hr_map in concept_by_hr.values():
        for c_id, val in hr_map.items():
            day_concept_totals[c_id] = day_concept_totals.get(c_id, 0.0) + val

    ref_day_summary = ref_builder.get_summary_by_weekday(weekday)
    raw_day_drivers = [
        ConceptContribution(
            concept_id=c_id,
            concept_label=_concept_label(c_id),
            rentals_delta=float(val),
            narrative=_describe_concept(c_id, val, day_sorted, ref_day_summary),
        )
        for c_id, val in day_concept_totals.items()
        if abs(val) >= 15.0
    ]
    day_drivers = _sort_drivers_for_direction(raw_day_drivers, day_delta)

    direction_word = "higher" if day_delta >= 0 else "lower"
    top_reasons_txt = "; ".join(
        f"{_lower_first_preserve_units(d.narrative)} ({_format_signed_rentals(d.rentals_delta)} rentals)"
        for d in day_drivers[:3]
    )
    if not top_reasons_txt:
        top_reasons_txt = "conditions closely match a typical day"

    day_summary_text = (
        f"Tomorrow ({weekday_name}) is projected at {pred_total:,.0f} total rentals, which is "
        f"about {abs(day_delta):,.0f} rentals {direction_word} than a typical {weekday_name} "
        f"({comp_total:,.0f}). Main drivers: {top_reasons_txt}."
    )

    # Also compute within-day TreeSHAP attributions relative to day's average hour
    # to quantify why each peak hour rises above the daily average
    shap_day, _base, z_day, _ = model.raw_margin_and_shap(day_sorted)
    day_mean_y = float(y_day.mean())
    within_day_concept_lift: dict[int, dict[str, float]] = {}
    for i in range(len(day_sorted)):
        hr_val = int(day_sorted["hr"].iloc[i])
        if model.target_transform == "none":
            diff_feat = shap_day[i] - shap_day.mean(axis=0)
            s_diff = float(diff_feat.sum())
            act = float(y_day[i] - day_mean_y)
            if abs(s_diff) > 1e-6:
                diff_feat = diff_feat * (act / s_diff)
        else:
            dz = z_day[i] - z_day
            dy = y_day[i] - y_day
            dphi = shap_day[i][None, :] - shap_day
            scale = np.where(np.abs(dz) > 1e-7, dy / np.where(np.abs(dz) > 1e-7, dz, 1.0), 0.0)
            diff_feat = (dphi * scale[:, None]).mean(axis=0)
        c_lift: dict[str, float] = {}
        for f_idx, col in enumerate(model.feature_cols):
            c_id, _ = FEATURE_CONCEPT_MAP[col]
            c_lift[c_id] = c_lift.get(c_id, 0.0) + float(diff_feat[f_idx])
        within_day_concept_lift[hr_val] = c_lift

    # Top 3 predicted peak hours
    top3_indices = np.argsort(-y_day)[:3]
    peak_explanations: list[PeakHourExplanation] = []
    for idx in top3_indices:
        hr_row = day_sorted.iloc[[idx]]
        pred_row = pred_sorted.iloc[idx]
        hr_val = int(hr_row["hr"].iloc[0])
        exp_val = float(pred_row["y_pred"])
        comp_val = float(comp_means[idx])
        delta_comp = exp_val - comp_val
        tod_lift = float(exp_val - day_mean_y)

        ref_hr_summary = ref_builder.get_summary_by_weekday(weekday, hr=hr_val)
        raw_hr_drivers = [
            ConceptContribution(
                concept_id=c_id,
                concept_label=_concept_label(c_id),
                rentals_delta=float(val),
                narrative=_describe_concept(c_id, val, hr_row, ref_hr_summary),
            )
            for c_id, val in concept_by_hr[hr_val].items()
            if abs(val) >= 3.0
        ]
        hr_drivers = _sort_drivers_for_direction(raw_hr_drivers, delta_comp)[:3]

        comp_dir = "more" if delta_comp >= 0 else "fewer"
        hr_lbl = format_hour_label(hr_val)
        hr_reason_str = ", ".join(
            f"{_lower_first_preserve_units(d.narrative)} ({_format_signed_rentals(d.rentals_delta)})"
            for d in hr_drivers[:2]
        )
        hourly_pattern_share = max(
            0.0,
            within_day_concept_lift[hr_val].get("time_of_day", 0.0)
            + within_day_concept_lift[hr_val].get("recent_demand", 0.0),
        )
        summary_hr = (
            f"Peak demand at {hr_lbl} ({exp_val:,.0f} expected rentals) rises "
            f"+{max(0.0, tod_lift):,.0f} above the day's hourly average ({day_mean_y:,.0f}), "
            f"propelled by the recurring {hr_lbl} activity surge (~+{hourly_pattern_share:,.0f} "
            f"from time-of-day & hourly pattern). Compared with a typical {weekday_name} at "
            f"{hr_lbl} ({comp_val:,.0f}), that is about {abs(delta_comp):,.0f} {comp_dir} rentals"
            + (f" — driven by {hr_reason_str}." if hr_reason_str else ".")
        )
        assert_no_technical_jargon(summary_hr)

        peak_explanations.append(
            PeakHourExplanation(
                hr=hr_val,
                hour_label=hr_lbl,
                expected_rentals=exp_val,
                low_rentals=float(pred_row["y_low"]),
                high_rentals=float(pred_row["y_high"]),
                comparable_typical=comp_val,
                delta_vs_comparable=delta_comp,
                within_day_lift=float(tod_lift),
                drivers=hr_drivers,
                summary_text=summary_hr,
            )
        )

    uncertainty = assess_day_uncertainty(
        day_sorted, pred_sorted, train_stats, model_name="lightgbm"
    )
    assert_no_technical_jargon(day_summary_text)
    assert_no_technical_jargon(uncertainty.summary_sentence)

    return DayExplanation(
        dteday=dteday,
        weekday_name=weekday_name,
        model_name="lightgbm",
        predicted_total=pred_total,
        actual_total=actual_total,
        comparable_day_total=comp_total,
        delta_vs_comparable=day_delta,
        uncertainty=uncertainty,
        day_drivers=day_drivers,
        day_summary_text=day_summary_text,
        peak_hours=peak_explanations,
    )


def explain_baseline_day(
    day_df: pd.DataFrame,
    day_pred_df: pd.DataFrame,
    train_stats: dict[str, object],
) -> DayExplanation:
    """Faithful rule-based explanation for the Same-Hour-Last-Week baseline."""
    day_sorted = day_df.sort_values("hr").reset_index(drop=True)
    pred_sorted = day_pred_df.sort_values("hr").reset_index(drop=True)

    dteday = str(day_sorted["dteday"].iloc[0])
    weekday = int(day_sorted["weekday"].iloc[0])
    weekday_name = WEEKDAY_NAMES[weekday]
    prev_week_date = (pd.to_datetime(dteday) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    y_day = pred_sorted["y_pred"].to_numpy(dtype=float)
    pred_total = float(y_day.sum())
    comp_total = float(
        train_stats["typical_total_by_weekday"].get(
            weekday, train_stats["global_median_daily_total"]
        )
    )
    day_delta = pred_total - comp_total
    actual_total = float(day_sorted["cnt"].sum()) if "cnt" in day_sorted.columns else None

    drivers = [
        ConceptContribution(
            concept_id="recent_demand",
            concept_label="Last week's exact ridership (copied unchanged)",
            rentals_delta=day_delta,
            narrative=f"Copies last {weekday_name} ({prev_week_date}) directly: {pred_total:,.0f} rentals",
        ),
        ConceptContribution(
            concept_id="precipitation_sky",
            concept_label="Weather adjustment (not used by baseline)",
            rentals_delta=0.0,
            narrative="No adjustment applied for tomorrow's temperature, rain, or holiday schedule",
        ),
    ]

    direction = "higher" if day_delta >= 0 else "lower"
    day_summary_text = (
        f"The simple baseline predicts {pred_total:,.0f} rentals by copying exact hourly ridership "
        f"from last {weekday_name} ({prev_week_date}), which is {abs(day_delta):,.0f} rentals "
        f"{direction} than a typical {weekday_name} ({comp_total:,.0f}). Because this rule uses "
        f"only last week's counts, it makes zero adjustments for tomorrow's weather or holidays."
    )

    top3_indices = np.argsort(-y_day)[:3]
    peak_explanations: list[PeakHourExplanation] = []
    for idx in top3_indices:
        pred_row = pred_sorted.iloc[idx]
        hr_val = int(pred_row["hr"])
        exp_val = float(pred_row["y_pred"])
        comp_val = float(train_stats["typical_hr_by_weekday"].get(f"{weekday}_{hr_val}", exp_val))
        delta_comp = exp_val - comp_val
        hr_lbl = format_hour_label(hr_val)
        comp_dir = "more" if delta_comp >= 0 else "fewer"
        summary_hr = (
            f"At {hr_lbl}, the baseline predicts {exp_val:,.0f} rentals simply because "
            f"{prev_week_date} recorded {exp_val:,.0f} rentals at {hr_lbl} "
            f"({abs(delta_comp):,.0f} {comp_dir} than a typical {weekday_name} at this hour). "
            f"Tomorrow's weather and holiday schedule are not factored in."
        )
        assert_no_technical_jargon(summary_hr)
        peak_explanations.append(
            PeakHourExplanation(
                hr=hr_val,
                hour_label=hr_lbl,
                expected_rentals=exp_val,
                low_rentals=float(pred_row["y_low"]),
                high_rentals=float(pred_row["y_high"]),
                comparable_typical=comp_val,
                delta_vs_comparable=delta_comp,
                within_day_lift=float(exp_val - y_day.mean()),
                drivers=[
                    ConceptContribution(
                        concept_id="recent_demand",
                        concept_label="Same hour 7 days prior",
                        rentals_delta=delta_comp,
                        narrative=f"Observed {exp_val:,.0f} rentals on {prev_week_date} at {hr_lbl}",
                    )
                ],
                summary_text=summary_hr,
            )
        )

    uncertainty = assess_day_uncertainty(
        day_sorted, pred_sorted, train_stats, model_name="baseline"
    )
    assert_no_technical_jargon(day_summary_text)
    assert_no_technical_jargon(uncertainty.summary_sentence)

    return DayExplanation(
        dteday=dteday,
        weekday_name=weekday_name,
        model_name="baseline",
        predicted_total=pred_total,
        actual_total=actual_total,
        comparable_day_total=comp_total,
        delta_vs_comparable=day_delta,
        uncertainty=uncertainty,
        day_drivers=drivers,
        day_summary_text=day_summary_text,
        peak_hours=peak_explanations,
    )


def explain_prophet_day(
    day_df: pd.DataFrame,
    day_pred_df: pd.DataFrame,
    prophet_components: pd.DataFrame,
    train_stats: dict[str, object],
) -> DayExplanation:
    """Faithful additive decomposition explanation directly from Prophet components."""
    day_sorted = day_df.sort_values("hr").reset_index(drop=True)
    pred_sorted = day_pred_df.sort_values("hr").reset_index(drop=True)
    dteday = str(day_sorted["dteday"].iloc[0])
    weekday = int(day_sorted["weekday"].iloc[0])
    weekday_name = WEEKDAY_NAMES[weekday]

    comp_day = prophet_components[prophet_components["dteday"] == dteday].sort_values("hr")
    y_day = pred_sorted["y_pred"].to_numpy(dtype=float)
    pred_total = float(y_day.sum())

    # Compare against comparable weekday average Prophet forecast across components
    all_comp = prophet_components.copy()
    all_comp["wd"] = pd.to_datetime(all_comp["ds"]).dt.dayofweek
    # Prophet dayofweek: Monday=0..Sunday=6; UCI: Sunday=0..Saturday=6
    uci_wd = (all_comp["wd"] + 1) % 7
    same_wd = all_comp[uci_wd == weekday]
    if len(same_wd) == 0:
        same_wd = all_comp

    comp_total = float(
        train_stats["typical_total_by_weekday"].get(
            weekday, train_stats["global_median_daily_total"]
        )
    )
    day_delta = pred_total - comp_total
    actual_total = float(day_sorted["cnt"].sum()) if "cnt" in day_sorted.columns else None

    reg_temp = float((comp_day["fcst_temp"] - same_wd["fcst_temp"].mean()).sum())
    reg_precip = float(
        (comp_day["fcst_is_precip"] - same_wd["fcst_is_precip"].mean()).sum()
        + (comp_day["fcst_hum"] - same_wd["fcst_hum"].mean()).sum()
    )
    reg_wind = float((comp_day["fcst_windspeed"] - same_wd["fcst_windspeed"].mean()).sum())
    reg_hol = float(comp_day.get("holidays", pd.Series([0.0])).sum())
    reg_trend = float(day_delta - (reg_temp + reg_precip + reg_wind + reg_hol))

    ref_summary = {"mean_temp_c": 12.0}
    day_drivers = [
        ConceptContribution(
            "temperature",
            "Forecasted temperature effect",
            reg_temp,
            _describe_concept("temperature", reg_temp, day_sorted, ref_summary),
        ),
        ConceptContribution(
            "precipitation_sky",
            "Forecasted sky & humidity effect",
            reg_precip,
            _describe_concept("precipitation_sky", reg_precip, day_sorted, ref_summary),
        ),
        ConceptContribution(
            "wind",
            "Forecasted wind effect",
            reg_wind,
            _describe_concept("wind", reg_wind, day_sorted, ref_summary),
        ),
        ConceptContribution(
            "holiday_schedule",
            "Holiday component",
            reg_hol,
            _describe_concept("holiday_schedule", reg_hol, day_sorted, ref_summary),
        ),
        ConceptContribution(
            "seasonal_trend",
            "Trend & seasonal curve",
            reg_trend,
            _describe_concept("seasonal_trend", reg_trend, day_sorted, ref_summary),
        ),
    ]
    day_drivers = sorted(
        [d for d in day_drivers if abs(d.rentals_delta) >= 10.0],
        key=lambda x: abs(x.rentals_delta),
        reverse=True,
    )

    direction = "higher" if day_delta >= 0 else "lower"
    top_txt = "; ".join(
        f"{_lower_first_preserve_units(d.narrative)} ({_format_signed_rentals(d.rentals_delta)} rentals)"
        for d in day_drivers[:3]
    )
    day_summary_text = (
        f"Prophet forecasts {pred_total:,.0f} total rentals on {weekday_name}, about "
        f"{abs(day_delta):,.0f} {direction} than a typical {weekday_name} ({comp_total:,.0f}). "
        f"Additive decomposition attributes this to: {top_txt}."
    )

    top3_indices = np.argsort(-y_day)[:3]
    peak_explanations: list[PeakHourExplanation] = []
    for idx in top3_indices:
        pred_row = pred_sorted.iloc[idx]
        hr_val = int(pred_row["hr"])
        exp_val = float(pred_row["y_pred"])
        comp_val = float(train_stats["typical_hr_by_weekday"].get(f"{weekday}_{hr_val}", exp_val))
        delta_comp = exp_val - comp_val
        hr_lbl = format_hour_label(hr_val)
        c_row = comp_day.iloc[idx]
        summary_hr = (
            f"Peak at {hr_lbl} ({exp_val:,.0f} expected rentals) combines Prophet's workday/weekend "
            f"daily wave with weather regressor shifts ({_format_signed_rentals(delta_comp)} vs "
            f"typical {weekday_name} at {hr_lbl}: {comp_val:,.0f})."
        )
        assert_no_technical_jargon(summary_hr)
        peak_explanations.append(
            PeakHourExplanation(
                hr=hr_val,
                hour_label=hr_lbl,
                expected_rentals=exp_val,
                low_rentals=float(pred_row["y_low"]),
                high_rentals=float(pred_row["y_high"]),
                comparable_typical=comp_val,
                delta_vs_comparable=delta_comp,
                within_day_lift=float(
                    c_row.get("daily_workday", 0.0) + c_row.get("daily_non_workday", 0.0)
                ),
                drivers=day_drivers[:2],
                summary_text=summary_hr,
            )
        )

    uncertainty = assess_day_uncertainty(day_sorted, pred_sorted, train_stats, model_name="prophet")
    assert_no_technical_jargon(day_summary_text)
    return DayExplanation(
        dteday=dteday,
        weekday_name=weekday_name,
        model_name="prophet",
        predicted_total=pred_total,
        actual_total=actual_total,
        comparable_day_total=comp_total,
        delta_vs_comparable=day_delta,
        uncertainty=uncertainty,
        day_drivers=day_drivers,
        day_summary_text=day_summary_text,
        peak_hours=peak_explanations,
    )


def explain_chronos_day(
    day_df: pd.DataFrame,
    day_pred_df: pd.DataFrame,
    train_stats: dict[str, object],
) -> DayExplanation:
    """Faithful univariate context-driven explanation for Chronos-Bolt."""
    day_sorted = day_df.sort_values("hr").reset_index(drop=True)
    pred_sorted = day_pred_df.sort_values("hr").reset_index(drop=True)
    dteday = str(day_sorted["dteday"].iloc[0])
    weekday = int(day_sorted["weekday"].iloc[0])
    weekday_name = WEEKDAY_NAMES[weekday]

    y_day = pred_sorted["y_pred"].to_numpy(dtype=float)
    pred_total = float(y_day.sum())
    comp_total = float(
        train_stats["typical_total_by_weekday"].get(
            weekday, train_stats["global_median_daily_total"]
        )
    )
    day_delta = pred_total - comp_total
    actual_total = float(day_sorted["cnt"].sum()) if "cnt" in day_sorted.columns else None
    prev_total = float(day_sorted["prev_day_total"].iloc[0])

    drivers = [
        ConceptContribution(
            concept_id="recent_demand",
            concept_label="Recent multi-week ridership sequence",
            rentals_delta=day_delta,
            narrative=f"Zero-shot sequence extrapolation from recent days (yesterday: {prev_total:,.0f} rentals)",
        ),
        ConceptContribution(
            concept_id="precipitation_sky",
            concept_label="Tomorrow's weather & holiday flags (unobserved)",
            rentals_delta=0.0,
            narrative="Univariate foundation model does not read weather forecasts or holiday flags",
        ),
    ]

    direction = "higher" if day_delta >= 0 else "lower"
    day_summary_text = (
        f"Chronos-Bolt projects {pred_total:,.0f} total rentals ({abs(day_delta):,.0f} {direction} "
        f"than a typical {weekday_name} at {comp_total:,.0f}) purely from the historical hourly "
        f"ridership sequence ending last night ({prev_total:,.0f} yesterday). It does not see "
        f"tomorrow's weather forecast or public holiday schedule."
    )

    top3_indices = np.argsort(-y_day)[:3]
    peak_explanations: list[PeakHourExplanation] = []
    for idx in top3_indices:
        pred_row = pred_sorted.iloc[idx]
        hr_val = int(pred_row["hr"])
        exp_val = float(pred_row["y_pred"])
        comp_val = float(train_stats["typical_hr_by_weekday"].get(f"{weekday}_{hr_val}", exp_val))
        delta_comp = exp_val - comp_val
        hr_lbl = format_hour_label(hr_val)
        summary_hr = (
            f"At {hr_lbl}, Chronos-Bolt projects {exp_val:,.0f} rentals by continuing the recurring "
            f"daily/weekly rhythm learned from recent weeks ({_format_signed_rentals(delta_comp)} vs "
            f"a typical {weekday_name} at {hr_lbl})."
        )
        assert_no_technical_jargon(summary_hr)
        peak_explanations.append(
            PeakHourExplanation(
                hr=hr_val,
                hour_label=hr_lbl,
                expected_rentals=exp_val,
                low_rentals=float(pred_row["y_low"]),
                high_rentals=float(pred_row["y_high"]),
                comparable_typical=comp_val,
                delta_vs_comparable=delta_comp,
                within_day_lift=float(exp_val - y_day.mean()),
                drivers=drivers[:1],
                summary_text=summary_hr,
            )
        )

    uncertainty = assess_day_uncertainty(
        day_sorted, pred_sorted, train_stats, model_name="chronos_bolt"
    )
    assert_no_technical_jargon(day_summary_text)
    return DayExplanation(
        dteday=dteday,
        weekday_name=weekday_name,
        model_name="chronos_bolt",
        predicted_total=pred_total,
        actual_total=actual_total,
        comparable_day_total=comp_total,
        delta_vs_comparable=day_delta,
        uncertainty=uncertainty,
        day_drivers=drivers,
        day_summary_text=day_summary_text,
        peak_hours=peak_explanations,
    )


def validate_explanations_batch(
    model: LightGBMForecaster,
    ref_builder: ComparableReferenceBuilder,
    test_df: pd.DataFrame,
    test_preds_df: pd.DataFrame,
    train_stats: dict[str, object],
) -> dict[str, Any]:
    """Verify additivity, jargon absence, and counterfactual directional faithfulness across all 28 test days."""
    max_additivity_err = 0.0
    jargon_violations = 0
    perturbation_checks: list[dict[str, Any]] = []

    for dteday in sorted(test_df["dteday"].unique()):
        day_df = test_df[test_df["dteday"] == dteday].sort_values("hr").copy()
        day_pred = test_preds_df[test_preds_df["dteday"] == dteday].sort_values("hr").copy()

        # Check exact additivity of hourly concept deltas
        y_day, comp_means, _fd, concept_by_hr = ref_builder.lgbm_hourly_concept_deltas(
            model, day_df, model.target_transform
        )
        for idx, hr_val in enumerate(day_df["hr"].astype(int)):
            c_sum = sum(concept_by_hr[hr_val].values())
            err = abs(c_sum - (float(y_day[idx]) - float(comp_means[idx])))
            max_additivity_err = max(max_additivity_err, err)

        exp = explain_lgbm_day(model, ref_builder, day_df, day_pred, train_stats)
        try:
            assert_no_technical_jargon(exp.day_summary_text)
            assert_no_technical_jargon(exp.uncertainty.summary_sentence)
            for p in exp.peak_hours:
                assert_no_technical_jargon(p.summary_text)
        except ValueError:
            jargon_violations += 1

        # Counterfactual perturbation on strongest actionable forecast factor
        orig_total = float(model.predict_frame(day_df)["y_pred"].sum())
        precip_cited = sum(
            d.rentals_delta for d in exp.day_drivers if d.concept_id == "precipitation_sky"
        )
        hol_cited = sum(
            d.rentals_delta for d in exp.day_drivers if d.concept_id == "holiday_schedule"
        )
        if int((day_df["fcst_weathersit"] >= 3).sum()) > 0 and precip_cited < -20.0:
            # Remove forecasted precipitation -> expect demand increase
            cf_df = day_df.copy()
            cf_df["fcst_weathersit"] = 1
            cf_df["fcst_is_precip"] = 0
            cf_df["fcst_hum"] = np.minimum(cf_df["fcst_hum"], 0.55)
            cf_total = float(model.predict_frame(cf_df)["y_pred"].sum())
            perturbation_checks.append(
                {
                    "dteday": dteday,
                    "factor_tested": "Clear sky instead of forecasted rain/snow",
                    "cited_driver_rentals": round(precip_cited, 1),
                    "actual_model_shift": round(cf_total - orig_total, 1),
                    "direction_matches": (cf_total - orig_total) > 0,
                }
            )
        elif int(day_df["holiday"].max()) == 1 and hol_cited < -20.0:
            cf_df = day_df.copy()
            cf_df["holiday"] = 0
            cf_df["workingday"] = 1
            cf_total = float(model.predict_frame(cf_df)["y_pred"].sum())
            perturbation_checks.append(
                {
                    "dteday": dteday,
                    "factor_tested": "Regular workday instead of official holiday",
                    "cited_driver_rentals": round(hol_cited, 1),
                    "actual_model_shift": round(cf_total - orig_total, 1),
                    "direction_matches": (cf_total - orig_total) > 0,
                }
            )
        else:
            # Warmup +6C counterfactual -> expect higher demand
            cf_df = day_df.copy()
            delta_norm = 6.0 / TEMP_SCALE_C
            cf_df["fcst_temp"] = np.clip(cf_df["fcst_temp"] + delta_norm, 0.0, 1.0)
            cf_df["fcst_feels_like"] = np.clip(
                cf_df["fcst_feels_like"] + delta_norm * 0.85, 0.0, 1.0
            )
            cf_df["fcst_temp_delta_vs_yday"] = cf_df["fcst_temp_delta_vs_yday"] + delta_norm
            cf_total = float(model.predict_frame(cf_df)["y_pred"].sum())
            perturbation_checks.append(
                {
                    "dteday": dteday,
                    "factor_tested": "Warmer forecast (+6°C)",
                    "cited_driver_rentals": round(
                        sum(
                            d.rentals_delta
                            for d in exp.day_drivers
                            if d.concept_id == "temperature"
                        ),
                        1,
                    ),
                    "actual_model_shift": round(cf_total - orig_total, 1),
                    "direction_matches": (cf_total - orig_total) > 0,
                }
            )

    concordant = sum(1 for c in perturbation_checks if c["direction_matches"])
    return {
        "n_days_checked": int(test_df["dteday"].nunique()),
        "max_additivity_error_rentals": round(float(max_additivity_err), 4),
        "jargon_violations": jargon_violations,
        "counterfactual_concordance_pct": round(
            100.0 * concordant / max(len(perturbation_checks), 1), 1
        ),
        "counterfactual_samples": perturbation_checks,
    }
