"""Day-ahead weather simulation and 3-regime weather provider (no future oracle leakage)."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.config import (
    ATEMP_SCALE_C,
    HUM_SCALE_PCT,
    RANDOM_SEED,
    TEMP_SCALE_C,
    WINDSPEED_SCALE_KMH,
)


def _deterministic_unit_normals(keys: list[str], salt: str, seed: int) -> np.ndarray:
    """Generate deterministic standard normal noise keyed per day/block (cross-day independent)."""
    out = np.empty(len(keys), dtype=float)
    for i, key in enumerate(keys):
        digest = hashlib.sha256(f"{seed}:{salt}:{key}".encode()).digest()
        u1 = (int.from_bytes(digest[:8], "little") + 0.5) / (2**64)
        u2 = (int.from_bytes(digest[8:16], "little") + 0.5) / (2**64)
        out[i] = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return out


def _deterministic_uniforms(keys: list[str], salt: str, seed: int) -> np.ndarray:
    """Generate deterministic uniform [0, 1) draws keyed per day/block."""
    out = np.empty(len(keys), dtype=float)
    for i, key in enumerate(keys):
        digest = hashlib.sha256(f"{seed}:{salt}:{key}".encode()).digest()
        out[i] = int.from_bytes(digest[:8], "little") / (2**64)
    return out


def compute_apparent_temperature_norm(
    temp_norm: pd.Series, hum_norm: pd.Series, wind_norm: pd.Series
) -> pd.Series:
    """Compute Steadman apparent temperature normalized to [0, 1] by ATEMP_SCALE_C."""
    temp_c = temp_norm * TEMP_SCALE_C
    hum_pct = (hum_norm * HUM_SCALE_PCT).clip(0.0, 100.0)
    wind_ms = (wind_norm * WINDSPEED_SCALE_KMH) / 3.6
    vapor_pressure = (hum_pct / 100.0) * 6.105 * np.exp((17.27 * temp_c) / (237.7 + temp_c))
    apparent_c = temp_c + 0.33 * vapor_pressure - 0.70 * wind_ms - 4.00
    return (apparent_c / ATEMP_SCALE_C).clip(0.0, 1.0)


def build_weather_regime(
    df: pd.DataFrame,
    regime: str = "forecast",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Attach forecast-time weather columns (`fcst_*`) under the requested regime.

    Regimes:
      - `forecast`: Realistic 3h-smoothed day-ahead NWP weather with calibrated errors
        (temp ~1.6 C std, hum ~7% std, wind ~3.8 km/h std, occasional +-1 weathersit
        boundary error). Realized `atemp` is dropped and recomputed from forecasted vars.
      - `persistence`: Strictly historical D-1 same-hour observed weather (zero day-D input).
      - `oracle`: Exact realized weather from hour.csv (offline diagnostic upper bound).
    """
    out = df.copy()
    if regime == "oracle":
        out["fcst_temp"] = out["temp"].astype(float)
        out["fcst_feels_like"] = out["atemp"].astype(float)
        out["fcst_hum"] = out["hum"].astype(float)
        out["fcst_windspeed"] = out["windspeed"].astype(float)
        out["fcst_weathersit"] = out["weathersit"].astype(int)
        out["fcst_is_precip"] = (out["fcst_weathersit"] >= 3).astype(int)
        return out

    if regime == "persistence":
        out["fcst_temp"] = out["temp"].shift(24).bfill().astype(float)
        out["fcst_hum"] = out["hum"].shift(24).bfill().astype(float)
        out["fcst_windspeed"] = out["windspeed"].shift(24).bfill().astype(float)
        out["fcst_weathersit"] = out["weathersit"].shift(24).bfill().round().astype(int)
        out["fcst_feels_like"] = compute_apparent_temperature_norm(
            out["fcst_temp"], out["fcst_hum"], out["fcst_windspeed"]
        )
        out["fcst_is_precip"] = (out["fcst_weathersit"] >= 3).astype(int)
        return out

    if regime != "forecast":
        raise ValueError(f"Unknown weather regime: {regime!r}")

    # Smooth strictly within each day in 3-hour forecast blocks (never crossing midnight)
    block_id = out["hr"] // 3
    block_key = out["dteday"] + "_b" + block_id.astype(str)
    day_key = out["dteday"]

    # Within-day 3h block averages
    grp_cols = [out["dteday"], block_id]
    temp_block = out.groupby(grp_cols)["temp"].transform("mean")
    hum_block = out.groupby(grp_cols)["hum"].transform("mean")
    wind_block = out.groupby(grp_cols)["windspeed"].transform("mean")
    # Worst-case or rounded average sky condition in 3h forecast window
    ws_block = (
        out.groupby(grp_cols)["weathersit"]
        .transform(lambda s: int(np.round(np.mean(s))))
        .astype(int)
    )

    unique_days = day_key.unique().tolist()
    day_temp_err = dict(
        zip(
            unique_days,
            _deterministic_unit_normals(unique_days, "day_temp", seed) * 0.030,
            strict=True,
        )
    )
    day_hum_err = dict(
        zip(
            unique_days,
            _deterministic_unit_normals(unique_days, "day_hum", seed) * 0.050,
            strict=True,
        )
    )
    day_wind_err = dict(
        zip(
            unique_days,
            _deterministic_unit_normals(unique_days, "day_wind", seed) * 0.040,
            strict=True,
        )
    )

    unique_blocks = block_key.unique().tolist()
    blk_temp_err = dict(
        zip(
            unique_blocks,
            _deterministic_unit_normals(unique_blocks, "blk_temp", seed) * 0.025,
            strict=True,
        )
    )
    blk_hum_err = dict(
        zip(
            unique_blocks,
            _deterministic_unit_normals(unique_blocks, "blk_hum", seed) * 0.050,
            strict=True,
        )
    )
    blk_wind_err = dict(
        zip(
            unique_blocks,
            _deterministic_unit_normals(unique_blocks, "blk_wind", seed) * 0.040,
            strict=True,
        )
    )
    blk_ws_u = dict(
        zip(unique_blocks, _deterministic_uniforms(unique_blocks, "blk_ws", seed), strict=True)
    )

    out["fcst_temp"] = (temp_block + day_key.map(day_temp_err) + block_key.map(blk_temp_err)).clip(
        0.0, 1.0
    )
    out["fcst_hum"] = (hum_block + day_key.map(day_hum_err) + block_key.map(blk_hum_err)).clip(
        0.0, 1.0
    )
    out["fcst_windspeed"] = (
        wind_block + day_key.map(day_wind_err) + block_key.map(blk_wind_err)
    ).clip(0.0, 1.0)

    # Realistic categorical weather forecast noise (no severe storm oracle precision)
    ws_draw = block_key.map(blk_ws_u).to_numpy()
    ws_arr = ws_block.to_numpy().copy()
    fcst_ws = ws_arr.copy()
    for idx in range(len(ws_arr)):
        w = ws_arr[idx]
        u = ws_draw[idx]
        if w == 1:
            if u < 0.12:
                fcst_ws[idx] = 2
        elif w == 2:
            if u < 0.10:
                fcst_ws[idx] = 1
            elif u > 0.92:
                fcst_ws[idx] = 3
        elif w == 3:
            if u < 0.15:
                fcst_ws[idx] = 2
        elif w == 4 and u < 0.35:
            # Rare extreme storms are often forecasted as heavy level-3 rain/snow a day ahead
            fcst_ws[idx] = 3

    out["fcst_weathersit"] = fcst_ws.astype(int)
    out["fcst_is_precip"] = (out["fcst_weathersit"] >= 3).astype(int)
    out["fcst_feels_like"] = compute_apparent_temperature_norm(
        out["fcst_temp"], out["fcst_hum"], out["fcst_windspeed"]
    )
    return out
