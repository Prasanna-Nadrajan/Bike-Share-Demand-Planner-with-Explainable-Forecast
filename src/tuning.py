"""Pre-test rolling time-series cross-validation tuning (strictly < 2012-12-04)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import CV_FOLDS
from src.features import FEATURE_SETS
from src.models.feature_gbdt import LightGBMForecaster


def _eval_lgbm_cv(
    df_features: pd.DataFrame,
    **lgbm_kwargs: Any,
) -> dict[str, float]:
    """Evaluate a LightGBM configuration across pre-test rolling CV folds."""
    maes: list[float] = []
    rmses: list[float] = []
    t0 = time.perf_counter()

    for val_start, val_end in CV_FOLDS:
        train_sub = df_features[df_features["dteday"] < val_start]
        val_dates = sorted(
            df_features.loc[
                (df_features["dteday"] >= val_start) & (df_features["dteday"] <= val_end),
                "dteday",
            ].unique()
        )
        model = LightGBMForecaster(**lgbm_kwargs)
        model.fit(train_sub, fit_quantiles=False)
        pred = model.predict_rolling(df_features, val_dates).df

        truth = df_features[(df_features["dteday"].isin(val_dates)) & (df_features["is_observed"])][
            ["dteday", "hr", "cnt"]
        ]
        merged = truth.merge(pred, on=["dteday", "hr"], how="inner")
        maes.append(float(mean_absolute_error(merged["cnt"], merged["y_pred"])))
        rmses.append(float(root_mean_squared_error(merged["cnt"], merged["y_pred"])))

    return {
        "cv_mae": round(float(np.mean(maes)), 2),
        "cv_rmse": round(float(np.mean(rmses)), 2),
        "cv_seconds": round(time.perf_counter() - t0, 2),
    }


def run_tuning_suite(df_features: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run controlled ablations across 4 hyperparameter dimensions on pre-test CV folds.

    Returns (ablation_results_df, best_lgbm_params).
    """
    rows: list[dict[str, Any]] = []

    base_params: dict[str, Any] = {
        "feature_cols": FEATURE_SETS["full_causal"],
        "history_days": None,
        "recency_half_life_days": 365.0,
        "target_transform": "log1p",
        "objective": "regression",
        "n_estimators": 500,
        "learning_rate": 0.04,
        "num_leaves": 31,
        "max_depth": 7,
        "min_child_samples": 20,
    }

    # 1. Training window & recency weighting
    window_configs = [
        ("Last 90 days", {"history_days": 90, "recency_half_life_days": None}),
        ("Last 180 days", {"history_days": 180, "recency_half_life_days": None}),
        ("Last 365 days", {"history_days": 365, "recency_half_life_days": None}),
        ("Full history (unweighted)", {"history_days": None, "recency_half_life_days": None}),
        ("Full history + 365d half-life", {"history_days": None, "recency_half_life_days": 365.0}),
        ("Full history + 180d half-life", {"history_days": None, "recency_half_life_days": 180.0}),
    ]
    best_win_cfg = window_configs[0][1]
    best_win_mae = float("inf")
    for label, override in window_configs:
        cfg = {**base_params, **override}
        res = _eval_lgbm_cv(df_features, **cfg)
        rows.append({"dimension": "Training Window & Recency", "setting": label, **res})
        if res["cv_mae"] < best_win_mae:
            best_win_mae = res["cv_mae"]
            best_win_cfg = override
    base_params.update(best_win_cfg)

    # 2. Feature & lag complexity
    feat_configs = [
        ("Calendar + Forecast Weather only (no lags)", "calendar_weather"),
        ("+ Basic Lags (24h, 168h)", "basic_lags"),
        ("+ Full Causal Lags, Origin State & Worktype 4w", "full_causal"),
    ]
    best_feat_key = "full_causal"
    best_feat_mae = float("inf")
    for label, f_key in feat_configs:
        cfg = {**base_params, "feature_cols": FEATURE_SETS[f_key]}
        res = _eval_lgbm_cv(df_features, **cfg)
        rows.append({"dimension": "Feature / Lag Set", "setting": label, **res})
        if res["cv_mae"] < best_feat_mae:
            best_feat_mae = res["cv_mae"]
            best_feat_key = f_key
    base_params["feature_cols"] = FEATURE_SETS[best_feat_key]

    # 3. Tree complexity & regularization
    depth_configs = [
        (
            "Shallow (leaves=15, depth=5, min_child=30)",
            {"num_leaves": 15, "max_depth": 5, "min_child_samples": 30},
        ),
        (
            "Balanced (leaves=31, depth=7, min_child=20)",
            {"num_leaves": 31, "max_depth": 7, "min_child_samples": 20},
        ),
        (
            "Richer (leaves=63, depth=9, min_child=15)",
            {"num_leaves": 63, "max_depth": 9, "min_child_samples": 15},
        ),
        (
            "Deep (leaves=127, depth=-1, min_child=10)",
            {"num_leaves": 127, "max_depth": -1, "min_child_samples": 10},
        ),
    ]
    best_depth_cfg = depth_configs[1][1]
    best_depth_mae = float("inf")
    for label, override in depth_configs:
        cfg = {**base_params, **override}
        res = _eval_lgbm_cv(df_features, **cfg)
        rows.append({"dimension": "Tree Depth & Leaves", "setting": label, **res})
        if res["cv_mae"] < best_depth_mae:
            best_depth_mae = res["cv_mae"]
            best_depth_cfg = override
    base_params.update(best_depth_cfg)

    # 4. Target transform & loss objective
    loss_configs = [
        ("Raw counts (L2 / MSE)", {"target_transform": "none", "objective": "regression"}),
        ("Raw counts (L1 / MAE)", {"target_transform": "none", "objective": "regression_l1"}),
        ("log1p(cnt) + L2", {"target_transform": "log1p", "objective": "regression"}),
        ("Poisson count regression", {"target_transform": "poisson", "objective": "poisson"}),
    ]
    best_loss_cfg = loss_configs[2][1]
    best_loss_mae = float("inf")
    for label, override in loss_configs:
        cfg = {**base_params, **override}
        res = _eval_lgbm_cv(df_features, **cfg)
        rows.append({"dimension": "Loss Objective & Transform", "setting": label, **res})
        if res["cv_mae"] < best_loss_mae:
            best_loss_mae = res["cv_mae"]
            best_loss_cfg = override
    base_params.update(best_loss_cfg)

    return pd.DataFrame(rows), base_params
