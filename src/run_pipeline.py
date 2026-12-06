"""End-to-end training, pre-test CV tuning, rolling 28-day evaluation, and explanation audit."""

from __future__ import annotations

import json
import time
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import ARTIFACTS_DIR, CV_FOLDS, TEST_START_DATE
from src.data_loader import load_hourly_grid
from src.evaluate import (
    compute_forecast_metrics,
    compute_regime_comparison,
    evaluate_models_on_test,
)
from src.explainability import (
    ComparableReferenceBuilder,
    explain_baseline_day,
    explain_chronos_day,
    explain_lgbm_day,
    explain_prophet_day,
    validate_explanations_batch,
)
from src.features import build_feature_matrix
from src.leakage_audit import verify_no_future_leakage
from src.models import (
    ChronosBoltForecaster,
    LightGBMForecaster,
    ProphetForecaster,
    SameHourLastWeekBaseline,
)
from src.recommendations import generate_operator_recommendation
from src.tuning import run_tuning_suite
from src.uncertainty import calibrate_conformal_margin, compute_training_regime_stats
from src.weather_forecast import build_weather_regime


def _tune_prophet_and_chronos(df_fcst: pd.DataFrame) -> tuple[pd.DataFrame, float, int]:
    """Quick pre-test validation ablation for Prophet prior and Chronos-Bolt context length."""
    val_start, val_end = CV_FOLDS[-1]
    train_sub = df_fcst[df_fcst["dteday"] < val_start]
    val_dates = sorted(
        df_fcst.loc[
            (df_fcst["dteday"] >= val_start) & (df_fcst["dteday"] <= val_end), "dteday"
        ].unique()
    )
    truth = df_fcst[df_fcst["dteday"].isin(val_dates) & df_fcst["is_observed"]][
        ["dteday", "hr", "cnt"]
    ]

    extra_rows: list[dict[str, Any]] = []

    best_prior = 0.05
    best_p_mae = float("inf")
    for prior in (0.01, 0.05, 0.20):
        t0 = time.perf_counter()
        m = ProphetForecaster(history_days=365, changepoint_prior_scale=prior)
        m.fit(train_sub)
        pred = m.predict_rolling(df_fcst, val_dates).df
        merged = truth.merge(pred, on=["dteday", "hr"], how="inner")
        mae = round(float(mean_absolute_error(merged["cnt"], merged["y_pred"])), 2)
        rmse = round(float(root_mean_squared_error(merged["cnt"], merged["y_pred"])), 2)
        extra_rows.append(
            {
                "dimension": "Prophet Changepoint Prior",
                "setting": f"changepoint_prior_scale={prior} (365d)",
                "cv_mae": mae,
                "cv_rmse": rmse,
                "cv_seconds": round(time.perf_counter() - t0, 2),
            }
        )
        if mae < best_p_mae:
            best_p_mae = mae
            best_prior = prior

    best_ctx = 512
    best_c_mae = float("inf")
    chronos_shared = ChronosBoltForecaster(model_id="amazon/chronos-bolt-small", context_length=512)
    chronos_shared.fit(train_sub)
    for ctx_len in (168, 512, 1024):
        t0 = time.perf_counter()
        chronos_shared.context_length = ctx_len
        pred = chronos_shared.predict_rolling(df_fcst, val_dates).df
        merged = truth.merge(pred, on=["dteday", "hr"], how="inner")
        mae = round(float(mean_absolute_error(merged["cnt"], merged["y_pred"])), 2)
        rmse = round(float(root_mean_squared_error(merged["cnt"], merged["y_pred"])), 2)
        extra_rows.append(
            {
                "dimension": "Chronos-Bolt Context Window",
                "setting": f"context_length={ctx_len}h ({ctx_len // 24}d)",
                "cv_mae": mae,
                "cv_rmse": rmse,
                "cv_seconds": round(time.perf_counter() - t0, 2),
            }
        )
        if mae < best_c_mae:
            best_c_mae = mae
            best_ctx = ctx_len

    return pd.DataFrame(extra_rows), best_prior, best_ctx


def run_all() -> None:
    """Execute full reproducible pipeline and write artifacts to artifacts/."""
    pipeline_t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Loading hourly grid and running leakage audit...")
    grid = load_hourly_grid()
    leakage_results = verify_no_future_leakage(grid, probe_date="2012-12-15")
    if not all(leakage_results.values()):
        raise RuntimeError(f"Leakage audit failed: {leakage_results}")

    print("[2/7] Building causal features under realistic day-ahead weather forecast...")
    df_fcst = build_feature_matrix(build_weather_regime(grid, regime="forecast"))
    train_df = df_fcst[df_fcst["dteday"] < TEST_START_DATE].copy()
    test_df = df_fcst[df_fcst["dteday"] >= TEST_START_DATE].copy()
    test_dates = sorted(test_df["dteday"].unique().tolist())

    print("[3/7] Running pre-test rolling CV tuning (LightGBM, Prophet, Chronos-Bolt)...")
    lgbm_tuning_df, best_lgbm_params = run_tuning_suite(df_fcst)
    extra_tuning_df, best_prophet_prior, best_chronos_ctx = _tune_prophet_and_chronos(df_fcst)
    tuning_df = pd.concat([lgbm_tuning_df, extra_tuning_df], ignore_index=True)

    print("[4/7] Calibrating split-conformal intervals on last pre-test CV fold...")
    cal_start, cal_end = CV_FOLDS[-1]
    cal_train = df_fcst[df_fcst["dteday"] < cal_start]
    cal_dates = sorted(
        df_fcst.loc[
            (df_fcst["dteday"] >= cal_start) & (df_fcst["dteday"] <= cal_end), "dteday"
        ].unique()
    )
    cal_lgbm = LightGBMForecaster(**best_lgbm_params)
    cal_lgbm.fit(cal_train, fit_quantiles=True)
    cal_pred = cal_lgbm.predict_rolling(df_fcst, cal_dates).df
    cal_truth = df_fcst[df_fcst["dteday"].isin(cal_dates) & df_fcst["is_observed"]][
        ["dteday", "hr", "cnt"]
    ].merge(cal_pred, on=["dteday", "hr"], how="inner")
    conformal_margin = calibrate_conformal_margin(
        cal_truth["cnt"].to_numpy(dtype=float),
        cal_truth["y_low"].to_numpy(dtype=float),
        cal_truth["y_high"].to_numpy(dtype=float),
        coverage=0.80,
    )

    print("[5/7] Evaluating all 4 model families on 28-day held-out test period...")
    baseline_model = SameHourLastWeekBaseline()
    prophet_model = ProphetForecaster(history_days=365, changepoint_prior_scale=best_prophet_prior)
    chronos_model = ChronosBoltForecaster(
        model_id="amazon/chronos-bolt-small", context_length=best_chronos_ctx
    )
    lgbm_model = LightGBMForecaster(**best_lgbm_params)
    lgbm_model.conformal_margin = conformal_margin

    comparison_df, predictions = evaluate_models_on_test(
        models=[baseline_model, prophet_model, chronos_model, lgbm_model],
        train_df=train_df,
        full_df=df_fcst,
        test_dates=test_dates,
    )

    # Weather regime ablation on LightGBM (Persistence vs Day-Ahead Forecast vs Oracle)
    print("[6/7] Running 3-regime weather sensitivity ablation...")
    weather_rows: list[dict[str, Any]] = []
    oracle_pred_df: pd.DataFrame | None = None
    for regime in ("persistence", "forecast", "oracle"):
        df_reg = build_feature_matrix(build_weather_regime(grid, regime=regime))
        reg_train = df_reg[df_reg["dteday"] < TEST_START_DATE]
        reg_test_truth = df_reg[df_reg["dteday"].isin(test_dates)]
        m = LightGBMForecaster(**best_lgbm_params)
        m.conformal_margin = conformal_margin
        m.fit(reg_train, fit_quantiles=True)
        fcst = m.predict_rolling(df_reg, test_dates)
        mets = compute_forecast_metrics(reg_test_truth, fcst.df, observed_only=True)
        weather_rows.append({"weather_regime": regime, **mets})
        if regime == "oracle":
            oracle_pred_df = fcst.df[["dteday", "hr", "y_pred"]].rename(
                columns={"y_pred": "y_oracle"}
            )
    weather_ablation_df = pd.DataFrame(weather_rows)

    regime_comparison_df = compute_regime_comparison(
        test_df=test_df,
        predictions=predictions,
        model_labels={
            "lightgbm": lgbm_model.display_name,
            "baseline": baseline_model.display_name,
            "prophet": prophet_model.display_name,
            "chronos_bolt": chronos_model.display_name,
        },
    )

    print("[7/7] Generating faithful explanations, recommendations, and counterfactual audit...")
    train_stats = compute_training_regime_stats(train_df)
    ref_builder = ComparableReferenceBuilder(train_df)
    ref_builder.prepare_lgbm_reference(lgbm_model)

    explanations_payload: dict[str, dict[str, Any]] = {}
    for d in test_dates:
        day_df = test_df[test_df["dteday"] == d].sort_values("hr").copy()
        explanations_payload[d] = {}

        for m_id in ("lightgbm", "baseline", "prophet", "chronos_bolt"):
            p_df = predictions[m_id].df
            day_pred = p_df[p_df["dteday"] == d].sort_values("hr").copy()

            if m_id == "lightgbm":
                exp = explain_lgbm_day(lgbm_model, ref_builder, day_df, day_pred, train_stats)
            elif m_id == "baseline":
                exp = explain_baseline_day(day_df, day_pred, train_stats)
            elif m_id == "prophet":
                assert prophet_model.last_components_ is not None
                exp = explain_prophet_day(
                    day_df, day_pred, prophet_model.last_components_, train_stats
                )
            else:
                exp = explain_chronos_day(day_df, day_pred, train_stats)

            rec = generate_operator_recommendation(day_df, day_pred, exp.uncertainty)
            exp_dict = exp.to_dict()
            exp_dict["operator_recommendation"] = rec
            explanations_payload[d][m_id] = exp_dict

    validation_report = validate_explanations_batch(
        model=lgbm_model,
        ref_builder=ref_builder,
        test_df=test_df,
        test_preds_df=predictions["lightgbm"].df,
        train_stats=train_stats,
    )

    # Save artifacts
    test_df.to_csv(ARTIFACTS_DIR / "test_features.csv", index=False)
    pred_frames = []
    for m_id, fcst in predictions.items():
        tmp = fcst.df.copy()
        tmp["model_id"] = m_id
        pred_frames.append(tmp)
    all_preds_df = pd.concat(pred_frames, ignore_index=True).merge(
        test_df[["dteday", "hr", "cnt", "is_observed"]], on=["dteday", "hr"], how="left"
    )
    all_preds_df.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)
    comparison_df.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)
    tuning_df.to_csv(ARTIFACTS_DIR / "tuning_results.csv", index=False)
    weather_ablation_df.to_csv(ARTIFACTS_DIR / "weather_ablation.csv", index=False)
    regime_comparison_df.to_csv(ARTIFACTS_DIR / "regime_comparison.csv", index=False)
    if oracle_pred_df is not None:
        oracle_pred_df.to_csv(ARTIFACTS_DIR / "oracle_diagnostics.csv", index=False)

    with open(ARTIFACTS_DIR / "explanations.json", "w") as f:
        json.dump(explanations_payload, f, indent=2)
    with open(ARTIFACTS_DIR / "explanation_validation.json", "w") as f:
        json.dump(validation_report, f, indent=2)

    total_runtime = round(time.perf_counter() - pipeline_t0, 2)
    audit_payload = {
        **leakage_results,
        "conformal_margin_rentals": round(conformal_margin, 2),
        "best_lgbm_params": {
            k: (v if k != "feature_cols" else f"{len(v)} features")
            for k, v in best_lgbm_params.items()
        },
        "best_prophet_changepoint_prior": best_prophet_prior,
        "best_chronos_context_length": best_chronos_ctx,
        "total_pipeline_seconds": total_runtime,
    }
    with open(ARTIFACTS_DIR / "leakage_audit.json", "w") as f:
        json.dump(audit_payload, f, indent=2)

    lgbm_model._explainer = None
    ref_builder.shrink_for_serialization()
    joblib.dump(
        {
            "lgbm_model": lgbm_model,
            "ref_builder": ref_builder,
            "train_stats": train_stats,
        },
        ARTIFACTS_DIR / "lgbm_bundle.joblib",
        compress=5,
    )

    print("\n=== Pipeline Complete ===")
    print(f"Total CPU runtime: {total_runtime:.2f}s (limit: 600s)")
    print("\nModel Comparison (28-day held-out test, observed hours):")
    print(comparison_df.to_string(index=False))
    print("\nWeather Regime Ablation (Tuned LightGBM):")
    print(weather_ablation_df.to_string(index=False))
    print("\nExplanation Validation:", json.dumps(validation_report, indent=2))


if __name__ == "__main__":
    run_all()
