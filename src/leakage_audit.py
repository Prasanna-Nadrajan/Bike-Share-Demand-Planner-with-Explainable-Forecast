"""Automated anti-leakage perturbation audit for forecast-time features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import ALL_FEATURE_COLUMNS, build_feature_matrix
from src.weather_forecast import build_weather_regime


def verify_no_future_leakage(
    grid_df: pd.DataFrame,
    probe_date: str = "2012-12-15",
) -> dict[str, bool]:
    """Perturb future targets/weather and assert zero change in day-D features.

    Checks three invariants:
      1. Replacing cnt/casual/registered on >= probe_date with sentinel values
         causes zero change in ALL_FEATURE_COLUMNS on probe_date.
      2. Under `persistence` weather regime, replacing BOTH targets AND realized
         weather on >= probe_date causes zero change in ALL_FEATURE_COLUMNS on probe_date.
      3. Under `forecast` weather regime, replacing targets + `atemp` on >= probe_date
         and ALL columns on > probe_date causes zero change in ALL_FEATURE_COLUMNS on probe_date.
    """
    # 1. Target perturbation invariance (under forecast weather)
    base_fcst = build_feature_matrix(build_weather_regime(grid_df, regime="forecast"))
    pert_target = grid_df.copy()
    mask_ge = pert_target["dteday"] >= probe_date
    pert_target.loc[mask_ge, ["cnt", "casual", "registered"]] = 999999.0
    pert_target_fcst = build_feature_matrix(build_weather_regime(pert_target, regime="forecast"))

    probe_mask = base_fcst["dteday"] == probe_date
    diff_target = (
        base_fcst.loc[probe_mask, ALL_FEATURE_COLUMNS].to_numpy()
        - pert_target_fcst.loc[probe_mask, ALL_FEATURE_COLUMNS].to_numpy()
    )
    target_ok = bool(np.allclose(diff_target, 0.0, atol=1e-12))

    # 2. Full day-D+ invariance under persistence weather
    base_pers = build_feature_matrix(build_weather_regime(grid_df, regime="persistence"))
    pert_all_ge = grid_df.copy()
    pert_all_ge.loc[
        mask_ge, ["cnt", "casual", "registered", "temp", "atemp", "hum", "windspeed"]
    ] = 999999.0
    pert_all_ge.loc[mask_ge, "weathersit"] = 4
    pert_pers = build_feature_matrix(build_weather_regime(pert_all_ge, regime="persistence"))

    diff_pers = (
        base_pers.loc[probe_mask, ALL_FEATURE_COLUMNS].to_numpy()
        - pert_pers.loc[probe_mask, ALL_FEATURE_COLUMNS].to_numpy()
    )
    persistence_ok = bool(np.allclose(diff_pers, 0.0, atol=1e-12))

    # 3. Realized atemp + strictly future (> probe_date) invariance under forecast mode
    pert_future = grid_df.copy()
    mask_gt = pert_future["dteday"] > probe_date
    pert_future.loc[mask_ge, ["cnt", "casual", "registered", "atemp"]] = 999999.0
    pert_future.loc[mask_gt, ["temp", "hum", "windspeed"]] = 999999.0
    pert_future.loc[mask_gt, "weathersit"] = 4
    pert_fcst_future = build_feature_matrix(build_weather_regime(pert_future, regime="forecast"))

    diff_fcst = (
        base_fcst.loc[probe_mask, ALL_FEATURE_COLUMNS].to_numpy()
        - pert_fcst_future.loc[probe_mask, ALL_FEATURE_COLUMNS].to_numpy()
    )
    forecast_atemp_and_future_ok = bool(np.allclose(diff_fcst, 0.0, atol=1e-12))

    return {
        "target_leakage_free": target_ok,
        "persistence_future_invariant": persistence_ok,
        "forecast_atemp_and_future_invariant": forecast_atemp_and_future_ok,
    }
