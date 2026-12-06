"""Central configuration, domain mappings, and split constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "archive"
HOUR_CSV_PATH = DATA_DIR / "hour.csv"
DAY_CSV_PATH = DATA_DIR / "day.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"

# Strict held-out 28-day test split (no training/tuning uses >= TEST_START_DATE)
TEST_START_DATE = "2012-12-04"
TEST_END_DATE = "2012-12-31"
TEST_NUM_DAYS = 28

# Pre-test rolling validation windows (2 x 28 days strictly prior to 2012-12-04)
CV_FOLDS: tuple[tuple[str, str], ...] = (
    ("2012-10-09", "2012-11-05"),
    ("2012-11-06", "2012-12-03"),
)

RANDOM_SEED = 42

# Physical scaling factors documented in archive/Readme.txt
TEMP_SCALE_C = 41.0
ATEMP_SCALE_C = 50.0
HUM_SCALE_PCT = 100.0
WINDSPEED_SCALE_KMH = 67.0

# UCI Bike Sharing weekday encoding: 0=Sunday .. 6=Saturday
WEEKDAY_NAMES: dict[int, str] = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}

WEATHER_LABELS: dict[int, str] = {
    1: "Clear or partly cloudy",
    2: "Cloudy or misty",
    3: "Light rain or snow",
    4: "Heavy storm or freezing precipitation",
}

WEATHER_SHORT_LABELS: dict[int, str] = {
    1: "Clear",
    2: "Cloudy/Misty",
    3: "Light Rain/Snow",
    4: "Severe Storm",
}

# Raw dataset / feature identifiers forbidden in operator-facing text
BANNED_TECHNICAL_TOKENS: tuple[str, ...] = (
    "dteday",
    "weathersit",
    "workingday",
    "atemp",
    "hum",
    "windspeed",
    "mnth",
    "yr",
    "cnt",
    "lag_24",
    "lag_48",
    "lag_72",
    "lag_168",
    "lag_336",
    "hr_sin",
    "hr_cos",
    "doy_sin",
    "doy_cos",
    "fcst_temp",
    "fcst_hum",
    "fcst_windspeed",
    "fcst_weathersit",
    "fcst_feels_like",
    "fcst_is_precip",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "same_hr_same_worktype_4w",
    "same_hr_mean_7d",
    "same_hr_mean_28d",
    "rolling_7d_overall_mean",
    "rolling_28d_overall_mean",
    "trend_ratio_7d_28d",
    "prev_day_total",
    "last_obs_23h",
    "shap",
)


@dataclass(frozen=True)
class WeatherRegimeConfig:
    """Weather input availability mode for evaluation and leakage testing."""

    name: str
    description: str


WEATHER_REGIMES: dict[str, WeatherRegimeConfig] = {
    "forecast": WeatherRegimeConfig(
        name="forecast",
        description="Realistic imperfect 24h-ahead weather forecast (3h smoothed + NWP error, no oracle atemp)",
    ),
    "persistence": WeatherRegimeConfig(
        name="persistence",
        description="Strictly historical persistence weather from D-1 (zero day-D weather input)",
    ),
    "oracle": WeatherRegimeConfig(
        name="oracle",
        description="Realized hourly station weather from archive/hour.csv (offline diagnostic upper bound)",
    ),
}


def astronomical_season_name(month: int, day: int) -> str:
    """Return accurate Northern Hemisphere meteorological/astronomical season label."""
    if (month == 12 and day >= 21) or month in (1, 2) or (month == 3 and day < 20):
        return "Winter"
    if (month == 3 and day >= 20) or month in (4, 5) or (month == 6 and day < 21):
        return "Spring"
    if (month == 6 and day >= 21) or month in (7, 8) or (month == 9 and day < 22):
        return "Summer"
    return "Fall"


def format_hour_label(hr: int) -> str:
    """Convert 0..23 integer hour to human-friendly 12-hour clock label."""
    if hr == 0:
        return "12:00 AM"
    if hr < 12:
        return f"{hr}:00 AM"
    if hr == 12:
        return "12:00 PM"
    return f"{hr - 12}:00 PM"
