"""Unit tests verifying explanation faithfulness, plain-language guards, and uncertainty flags."""

from __future__ import annotations

import json

import pandas as pd
from src.config import ARTIFACTS_DIR
from src.explainability import assert_no_technical_jargon


def test_explanations_artifact_complete_and_jargon_free() -> None:
    """Every test day and model must have jargon-free day and peak-hour explanations."""
    exp_path = ARTIFACTS_DIR / "explanations.json"
    assert exp_path.exists(), "Run pipeline before running explanation tests."
    with open(exp_path) as f:
        explanations = json.load(f)

    assert len(explanations) == 28
    for dteday, per_model in explanations.items():
        for model_id in ("lightgbm", "baseline", "prophet", "chronos_bolt"):
            assert model_id in per_model, f"Missing {model_id} explanation on {dteday}"
            entry = per_model[model_id]
            assert_no_technical_jargon(entry["day_summary_text"])
            assert_no_technical_jargon(entry["uncertainty"]["summary_sentence"])
            assert len(entry["peak_hours"]) == 3
            for p in entry["peak_hours"]:
                assert_no_technical_jargon(p["summary_text"])


def test_model_switching_changes_explanations_and_forecasts() -> None:
    """Switching between LightGBM and Baseline must update predictions and explanation text."""
    with open(ARTIFACTS_DIR / "explanations.json") as f:
        explanations = json.load(f)

    sample_day = "2012-12-09"
    lgbm_exp = explanations[sample_day]["lightgbm"]
    base_exp = explanations[sample_day]["baseline"]
    assert lgbm_exp["day_summary_text"] != base_exp["day_summary_text"]
    assert lgbm_exp["predicted_total"] != base_exp["predicted_total"]


def test_unusual_days_signal_lower_reliability() -> None:
    """Routine normal days must signal High confidence while holidays/storms signal Low."""
    with open(ARTIFACTS_DIR / "explanations.json") as f:
        explanations = json.load(f)

    assert explanations["2012-12-12"]["lightgbm"]["uncertainty"]["level"] == "High"
    for unusual_day in ("2012-12-25", "2012-12-26"):
        unc = explanations[unusual_day]["lightgbm"]["uncertainty"]
        assert (
            unc["level"] == "Low"
        ), f"Expected Low reliability on {unusual_day}, got {unc['level']}"
        assert len(unc["reasons"]) >= 1


def test_explanation_validation_audit_passes() -> None:
    """Exact TreeSHAP additivity and high counterfactual directional concordance must hold."""
    with open(ARTIFACTS_DIR / "explanation_validation.json") as f:
        val = json.load(f)
    assert val["max_additivity_error_rentals"] < 0.5
    assert val["jargon_violations"] == 0
    assert val["counterfactual_concordance_pct"] >= 90.0


def test_model_comparison_under_cpu_budget() -> None:
    """All 4 models must appear in comparison table and stay well under 600s CPU budget."""
    comp = pd.read_csv(ARTIFACTS_DIR / "model_comparison.csv")
    assert set(comp["model_id"]) == {"lightgbm", "baseline", "prophet", "chronos_bolt"}
    assert float(comp["total_seconds"].sum()) < 600.0
