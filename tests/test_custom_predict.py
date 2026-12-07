"""Unit tests for manual feature prediction and Excel (.xlsx) batch prediction."""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import openpyxl
import pandas as pd
import pytest
from src.config import ARTIFACTS_DIR
from src.custom_predict import (
    build_sample_excel_workbooks,
    predict_and_explain_single_row,
    prepare_model_feature_frame,
    run_batch_excel_prediction,
)
from src.explainability import assert_no_technical_jargon


def _load_bundle() -> dict[str, object]:
    return joblib.load(ARTIFACTS_DIR / "lgbm_bundle.joblib")


def test_single_manual_feature_parity_and_explainability() -> None:
    """Supplying exact test row features must reproduce LightGBM prediction and jargon-free SHAP."""
    bundle = _load_bundle()
    tf = pd.read_csv(ARTIFACTS_DIR / "test_features.csv")
    tp = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")

    row = tf[(tf["dteday"] == "2012-12-12") & (tf["hr"] == 8)].copy()
    expected_y = float(
        tp[(tp["dteday"] == "2012-12-12") & (tp["hr"] == 8) & (tp["model_id"] == "lightgbm")][
            "y_pred"
        ].iloc[0]
    )

    featurized, meta = prepare_model_feature_frame(
        row.drop(columns=["cnt", "casual", "registered", "atemp"]),
        train_stats=bundle["train_stats"],
        weather_unit_mode="normalized",
    )
    res = predict_and_explain_single_row(
        bundle,
        featurized,
        derived_fields=meta["derived_fields"],
        imputed_fields=meta["imputed_fields"],
    )

    assert abs(res.y_pred - expected_y) < 1e-4
    assert 0.0 <= res.y_low <= res.y_pred <= res.y_high
    assert len(res.drivers) >= 1
    for drv in res.drivers:
        assert_no_technical_jargon(drv.narrative)
    assert_no_technical_jargon(res.confidence_note)


def test_simplified_manual_input_auto_completes_features() -> None:
    """Minimal physical inputs (°C, %, km/h) must predict sensibly without manual lag entry."""
    bundle = _load_bundle()
    minimal_df = pd.DataFrame(
        [
            {
                "dteday": "2012-12-12",
                "hr": 17,
                "holiday": 0,
                "temp_c": 14.0,
                "hum_pct": 60.0,
                "windspeed_kmh": 12.0,
                "weathersit": 1,
            }
        ]
    )
    featurized, meta = prepare_model_feature_frame(
        minimal_df,
        train_stats=bundle["train_stats"],
        weather_unit_mode="physical",
    )
    res = predict_and_explain_single_row(
        bundle,
        featurized,
        derived_fields=meta["derived_fields"],
        imputed_fields=meta["imputed_fields"],
    )
    assert res.y_pred > 100.0
    assert "lag_24" in meta["imputed_fields"]
    assert "hr_sin" in meta["derived_fields"]


def test_batch_excel_roundtrip_all_schemas() -> None:
    """Simple template, UCI raw schema, and full 39-feature test Excel files must output valid .xlsx."""
    bundle = _load_bundle()
    simple_bytes, full_bytes = build_sample_excel_workbooks(bundle["train_stats"])

    # 1. Simplified operator template (has Field_Guide as 2nd sheet)
    res_simple = run_batch_excel_prediction(bundle, simple_bytes)
    assert res_simple.row_count == 24
    assert res_simple.sheet_name == "Test_Features"
    assert {"predicted_rentals", "range_low_80", "range_high_80"}.issubset(
        res_simple.result_df.columns
    )
    assert (res_simple.result_df["range_low_80"] <= res_simple.result_df["predicted_rentals"]).all()
    assert (
        res_simple.result_df["predicted_rentals"] <= res_simple.result_df["range_high_80"]
    ).all()

    wb_out = openpyxl.load_workbook(io.BytesIO(res_simple.output_excel_bytes))
    assert wb_out.sheetnames == ["Predictions", "Summary_and_Audit"]
    read_back = pd.read_excel(
        io.BytesIO(res_simple.output_excel_bytes), sheet_name="Predictions", engine="openpyxl"
    )
    assert len(read_back) == 24
    assert "predicted_rentals" in read_back.columns

    # 2. Full 39-feature held-out test sample (72h)
    res_full = run_batch_excel_prediction(bundle, full_bytes)
    assert res_full.row_count == 72
    assert res_full.total_predicted > 5000.0

    # 3. UCI raw schema with ground-truth cnt excluded from inference + evaluated post-hoc
    tf = pd.read_csv(ARTIFACTS_DIR / "test_features.csv").head(24)
    uci_raw = tf[
        [
            "dteday",
            "hr",
            "holiday",
            "workingday",
            "weathersit",
            "temp",
            "atemp",
            "hum",
            "windspeed",
            "cnt",
        ]
    ].copy()
    buf_uci = io.BytesIO()
    with pd.ExcelWriter(buf_uci, engine="openpyxl") as writer:
        uci_raw.to_excel(writer, index=False)
    buf_uci.seek(0)

    res_uci = run_batch_excel_prediction(bundle, buf_uci.getvalue())
    assert res_uci.row_count == 24
    assert res_uci.eval_metrics is not None
    assert "abs_error" in res_uci.result_df.columns
    assert any("excluded from prediction inputs" in w for w in res_uci.warnings)


def test_batch_excel_rejects_empty_or_invalid_files() -> None:
    """Empty or missing-'hr' workbooks must raise clean descriptive ValueErrors."""
    bundle = _load_bundle()

    with pytest.raises(ValueError, match="empty"):
        run_batch_excel_prediction(bundle, b"")

    empty_df = pd.DataFrame(columns=["dteday", "hr", "temp_c"])
    buf_empty = io.BytesIO()
    with pd.ExcelWriter(buf_empty, engine="openpyxl") as writer:
        empty_df.to_excel(writer, index=False)
    with pytest.raises(ValueError, match="0 rows"):
        run_batch_excel_prediction(bundle, buf_empty.getvalue())

    bad_df = pd.DataFrame([{"dteday": "2012-12-12", "temp_c": 12.0}])
    buf_bad = io.BytesIO()
    with pd.ExcelWriter(buf_bad, engine="openpyxl") as writer:
        bad_df.to_excel(writer, index=False)
    with pytest.raises(ValueError, match="hr"):
        run_batch_excel_prediction(bundle, buf_bad.getvalue())


def test_app_custom_predict_tab_renders_and_submits() -> None:
    """AppTest must switch to Tab 4, load scenario preset, and submit manual prediction cleanly."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    at.button(key="footer_nav_custom").click().run()
    assert not at.exception
    assert at.session_state["main_tabs"] == ":material/edit_note: Custom predict & batch Excel"

    # Trigger preset and verify form fields + manual metrics update cleanly
    at.button(key="mp_preset_rain").click().run()
    assert not at.exception
    assert at.session_state["mp_hr"] == 17
    assert at.session_state["mp_weathersit"] == 3
    assert any("Predicted rentals" in m.label for m in at.metric)

    # Toggle unit scale to Normalized UCI and submit form cleanly
    at.segmented_control(key="mp_unit_mode").set_value("Normalized UCI [0–1]").run()
    assert not at.exception
    assert at.session_state["mp_temp"] <= 1.0
    submit_btns = [b for b in at.button if "Predict hourly bike rentals" in b.label]
    assert len(submit_btns) == 1
    submit_btns[0].click().run()
    assert not at.exception
    assert any("Predicted rentals" in m.label for m in at.metric)

    # Upload a sample .xlsx workbook through the UI file_uploader and verify batch output renders
    bundle = _load_bundle()
    simple_bytes, _ = build_sample_excel_workbooks(bundle["train_stats"])
    at.get("file_uploader")[0].upload(
        "sample_operator_features_24h.xlsx",
        simple_bytes,
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    assert not at.exception
    assert any("Excel rows predicted" in m.label for m in at.metric)
    assert len(at.dataframe) >= 1
