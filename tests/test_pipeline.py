"""End-to-end integrity tests for artifacts, tuning table, and weather ablation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from src.config import ARTIFACTS_DIR


def test_tuning_covers_at_least_three_settings() -> None:
    """Tuning log must record at least 3 distinct hyperparameter/feature dimensions."""
    tuning = pd.read_csv(ARTIFACTS_DIR / "tuning_results.csv")
    assert tuning["dimension"].nunique() >= 4
    assert len(tuning) >= 12


def test_weather_ablation_and_leakage_audit_saved() -> None:
    """Weather sensitivity regimes and leakage assertions must be recorded cleanly."""
    weather = pd.read_csv(ARTIFACTS_DIR / "weather_ablation.csv")
    assert set(weather["weather_regime"]) == {"persistence", "forecast", "oracle"}

    regime_df = pd.read_csv(ARTIFACTS_DIR / "regime_comparison.csv")
    assert set(regime_df["day_regime"]) == {"Normal Days", "Unusual Days (Holidays / Rain)"}
    assert len(regime_df) == 8

    oracle_diag = pd.read_csv(ARTIFACTS_DIR / "oracle_diagnostics.csv")
    assert len(oracle_diag) == 28 * 24

    with open(ARTIFACTS_DIR / "leakage_audit.json") as f:
        audit = json.load(f)
    assert audit["target_leakage_free"] is True
    assert audit["persistence_future_invariant"] is True
    assert audit["forecast_atemp_and_future_invariant"] is True
    assert audit["total_pipeline_seconds"] < 600.0


def test_streamlit_app_renders_and_updates_on_interaction() -> None:
    """Streamlit app must render cleanly and respond to model/date/counterfactual controls."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Switch model to baseline and verify error KPI changes
    model_select = at.selectbox(key="model_selector")
    lgbm_mae_metric = at.metric[0].value
    model_select.select("baseline").run()
    assert not at.exception
    assert at.metric[0].value != lgbm_mae_metric

    # Switch back to LightGBM and trigger unusual Christmas preset
    at.selectbox(key="model_selector").select("lightgbm").run()
    at.button(key="preset_holiday").click().run()
    assert not at.exception
    assert at.metric[3].value in {"Low", "Moderate"}

    # Verify footer copyright attribution & working footer navigation link
    assert any("Prasanna Nadrajan R" in c.value and "©" in c.value for c in at.caption)
    at.button(key="footer_nav_comp").click().run()
    assert not at.exception
    assert at.session_state["main_tabs"] == ":material/analytics: Model comparison & tuning"
