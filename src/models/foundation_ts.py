"""Pretrained time-series foundation model (Amazon Chronos-Bolt zero-shot)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from src.models.base import BaseForecaster, ForecastPrediction


class ChronosBoltForecaster(BaseForecaster):
    """Zero-shot rolling 24h-ahead forecaster using pretrained Chronos-Bolt on CPU."""

    name = "chronos_bolt"
    display_name = "Chronos-Bolt (Pretrained Foundation TS)"

    def __init__(
        self,
        model_id: str = "amazon/chronos-bolt-small",
        context_length: int = 512,
    ) -> None:
        self.model_id = model_id
        self.context_length = context_length
        self._pipeline: Any = None
        self._load_seconds: float = 0.0

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        from chronos import ChronosBoltPipeline

        t0 = time.perf_counter()
        try:
            self._pipeline = ChronosBoltPipeline.from_pretrained(
                self.model_id,
                device_map="cpu",
                local_files_only=True,
            )
        except OSError:
            self._pipeline = ChronosBoltPipeline.from_pretrained(
                self.model_id,
                device_map="cpu",
            )
        self._load_seconds = time.perf_counter() - t0

    def fit(self, train_df: pd.DataFrame) -> None:
        """Zero-shot pretrained model: loads pretrained weights without task fine-tuning."""
        self._ensure_loaded()

    def predict_contexts(
        self, contexts: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run batched 24h quantile inference on CPU for raw historical context arrays."""
        import torch

        self._ensure_loaded()
        tensors = [torch.tensor(ctx, dtype=torch.float32) for ctx in contexts]
        quantiles, _mean = self._pipeline.predict_quantiles(
            inputs=tensors,
            prediction_length=24,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        q_np = quantiles.detach().cpu().numpy()  # shape: (batch, 24, 3)
        y_low = np.clip(q_np[:, :, 0], 0.0, None)
        y_pred = np.clip(q_np[:, :, 1], 0.0, None)
        y_high = np.clip(q_np[:, :, 2], 0.0, None)
        return y_low, y_pred, y_high

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        target_dates: list[str],
    ) -> ForecastPrediction:
        """Predict each day D using strictly historical cnt up to D-1 23:00."""
        self._ensure_loaded()
        t0 = time.perf_counter()

        sorted_df = full_df.sort_values("timestamp").reset_index(drop=True)
        contexts: list[np.ndarray] = []
        target_rows: list[pd.DataFrame] = []

        ordered_dates = sorted(target_dates)
        for d in ordered_dates:
            hist = sorted_df[sorted_df["dteday"] < d]
            ctx = hist["cnt"].to_numpy(dtype=np.float32)[-self.context_length :]
            contexts.append(ctx)
            day_slice = sorted_df[sorted_df["dteday"] == d].sort_values("hr")
            target_rows.append(day_slice)

        y_low, y_pred, y_high = self.predict_contexts(contexts)

        frames: list[pd.DataFrame] = []
        for idx, day_slice in enumerate(target_rows):
            n_hrs = len(day_slice)
            hr_indices = day_slice["hr"].astype(int).to_numpy()
            frames.append(
                pd.DataFrame(
                    {
                        "dteday": day_slice["dteday"].values,
                        "hr": hr_indices,
                        "timestamp": day_slice["timestamp"].values,
                        "y_pred": y_pred[idx, hr_indices][:n_hrs],
                        "y_low": y_low[idx, hr_indices][:n_hrs],
                        "y_high": y_high[idx, hr_indices][:n_hrs],
                    }
                )
            )

        out = pd.concat(frames, ignore_index=True)
        elapsed = time.perf_counter() - t0
        return ForecastPrediction(
            df=out.sort_values(["dteday", "hr"]).reset_index(drop=True),
            model_name=self.name,
            fit_seconds=self._load_seconds,
            predict_seconds=elapsed,
        )
