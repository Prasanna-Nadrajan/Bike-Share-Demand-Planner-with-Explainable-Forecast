"""Common interface for rolling 24-hour-ahead bike-share forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass
class ForecastPrediction:
    """Standardized 24-hour forecast output container."""

    df: pd.DataFrame  # columns: dteday, hr, timestamp, y_pred, y_low, y_high
    model_name: str
    fit_seconds: float = 0.0
    predict_seconds: float = 0.0


class BaseForecaster(ABC):
    """Abstract base class enforcing rolling 24h-ahead causal prediction."""

    name: str = "base"
    display_name: str = "Base Forecaster"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame) -> None:
        """Fit model parameters strictly on pre-evaluation training data."""

    @abstractmethod
    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        target_dates: list[str],
    ) -> ForecastPrediction:
        """Generate rolling 24h-ahead predictions for each date in `target_dates`.

        For each target date D, the model may only observe target history strictly
        up to D-1 23:00 and forecast-time calendar/weather inputs for date D.
        """
