"""Unit tests verifying zero target, weather, or cross-day leakage."""

from __future__ import annotations

import re

from src.data_loader import load_hourly_grid
from src.features import ALL_FEATURE_COLUMNS, FEATURE_CONCEPT_MAP
from src.leakage_audit import verify_no_future_leakage


def test_hourly_grid_continuous_and_aligned() -> None:
    """Hourly grid must have 731 * 24 = 17544 rows with zero missing timestamps."""
    grid = load_hourly_grid()
    assert len(grid) == 731 * 24
    assert int(grid["is_observed"].sum()) == 17379
    test_obs = grid[grid["is_test"] & grid["is_observed"]]
    assert len(test_obs) == 670
    assert grid["dteday"].loc[grid["is_test"]].min() == "2012-12-04"
    assert grid["dteday"].loc[grid["is_test"]].max() == "2012-12-31"


def test_no_subday_lags_in_feature_schema() -> None:
    """Feature schema must never include sub-24h lags (lag_1..lag_23) or raw targets."""
    forbidden_subday = re.compile(r"^lag_(?:[1-9]|1\d|2[0-3])$")
    for col in ALL_FEATURE_COLUMNS:
        assert not forbidden_subday.match(col), f"Sub-day lag detected: {col}"
        assert col not in {"cnt", "casual", "registered", "atemp"}
        assert col in FEATURE_CONCEPT_MAP, f"Unmapped feature in concept dictionary: {col}"


def test_zero_future_leakage_on_test_dates() -> None:
    """Perturbing future targets/weather must leave probe-day features unchanged."""
    grid = load_hourly_grid()
    for probe in ("2012-12-04", "2012-12-15", "2012-12-25", "2012-12-31"):
        res = verify_no_future_leakage(grid, probe_date=probe)
        assert res["target_leakage_free"], f"Target leakage detected on {probe}"
        assert res["persistence_future_invariant"], f"Persistence leakage detected on {probe}"
        assert res[
            "forecast_atemp_and_future_invariant"
        ], f"Forecast atemp/future leakage detected on {probe}"
