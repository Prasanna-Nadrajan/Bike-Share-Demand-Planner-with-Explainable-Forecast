"""Load UCI Bike Sharing data and align onto a continuous hourly timeline."""

from __future__ import annotations

import pandas as pd

from src.config import DAY_CSV_PATH, HOUR_CSV_PATH, TEST_START_DATE


def load_hourly_grid(
    hour_path: str | None = None,
    day_path: str | None = None,
) -> pd.DataFrame:
    """Load hour.csv + day.csv and reindex onto a gap-free hourly grid.

    Missing timestamps in hour.csv correspond to zero-rental hours (verified against
    day.csv daily sums). Reindexing ensures fixed-offset lags (e.g., 24h, 168h) never
    silently shift across missing timestamps.
    """
    h_path = HOUR_CSV_PATH if hour_path is None else hour_path
    d_path = DAY_CSV_PATH if day_path is None else day_path

    raw_hour = pd.read_csv(h_path)
    raw_day = pd.read_csv(d_path)

    # Verify raw hour sums match day.csv totals
    daily_from_hour = raw_hour.groupby("dteday", as_index=False)["cnt"].sum()
    merged_check = raw_day[["dteday", "cnt"]].merge(
        daily_from_hour, on="dteday", suffixes=("_day", "_hour")
    )
    if (merged_check["cnt_day"] != merged_check["cnt_hour"]).any():
        raise ValueError("Daily rental totals in day.csv do not match hour.csv sums.")

    raw_hour["timestamp"] = pd.to_datetime(raw_hour["dteday"]) + pd.to_timedelta(
        raw_hour["hr"], unit="h"
    )
    raw_hour["is_observed"] = True

    full_idx = pd.date_range(
        start=raw_hour["timestamp"].min(),
        end=raw_hour["timestamp"].max(),
        freq="1h",
    )
    grid = pd.DataFrame({"timestamp": full_idx})
    grid["dteday"] = grid["timestamp"].dt.strftime("%Y-%m-%d")
    grid["hr"] = grid["timestamp"].dt.hour.astype(int)

    # Merge day-level calendar truth so omitted zero-rental hours inherit exact schedule flags
    day_meta = raw_day[
        ["dteday", "season", "yr", "mnth", "holiday", "weekday", "workingday"]
    ].copy()
    grid = grid.merge(day_meta, on="dteday", how="left")

    hour_cols = [
        "timestamp",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
        "casual",
        "registered",
        "cnt",
    ]
    grid = grid.merge(raw_hour[hour_cols], on="timestamp", how="left")

    observed_ts = set(raw_hour["timestamp"])
    grid["is_observed"] = grid["timestamp"].isin(observed_ts).astype(bool)
    for count_col in ("casual", "registered", "cnt"):
        grid[count_col] = grid[count_col].fillna(0).astype(float)

    # Fill weather on omitted zero-rental hours within/across adjacent hours cleanly
    weather_cols = ["weathersit", "temp", "atemp", "hum", "windspeed"]
    for col in weather_cols:
        grid[col] = grid[col].ffill().bfill()
    grid["weathersit"] = grid["weathersit"].round().astype(int)

    # Continuous day index (0 .. 730) for trend/split helpers
    grid["date"] = pd.to_datetime(grid["dteday"])
    grid["day_index"] = (grid["date"] - grid["date"].min()).dt.days.astype(int)
    grid["is_test"] = grid["dteday"] >= TEST_START_DATE

    return grid.sort_values("timestamp").reset_index(drop=True)
