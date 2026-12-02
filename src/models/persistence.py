"""Persistence baseline forecaster for strict Model A (CGM-only) glucose forecasting."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PersistencePredictionResult:
    """Container for Persistence baseline forecasts and timing."""

    y_pred: np.ndarray
    elapsed_seconds: float


class PersistenceBaseline:
    """Naive last-observation-carried-forward baseline: y_hat(t + h) = CGM(t)."""

    def __init__(self, n_horizons: int = 2) -> None:
        if n_horizons < 1:
            raise ValueError("n_horizons must be >= 1")
        self.n_horizons = n_horizons

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict future glucose as the anchor CGM value at the final lookback step.

        Parameters
        ----------
        X : np.ndarray
            Historical CGM array of shape `(N, L)` or `(N, L, 1)`.
        """
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[2] != 1:
                raise ValueError(
                    f"PersistenceBaseline requires strict univariate CGM input (C=1), got {arr.shape}"
                )
            arr_2d = arr[:, :, 0]
        elif arr.ndim == 2:
            arr_2d = arr
        else:
            raise ValueError(f"Expected 2D or 3D input array, got shape {arr.shape}")

        if arr_2d.shape[0] == 0 or arr_2d.shape[1] < 1:
            raise ValueError(f"Input array must have N >= 1 and L >= 1, got {arr.shape}")
        if not np.all(np.isfinite(arr_2d)):
            raise ValueError("Input CGM sequences contain non-finite values")

        last_cgm = arr_2d[:, -1:]
        return np.repeat(last_cgm, self.n_horizons, axis=1).astype(np.float32)

    def predict_timed(self, X: np.ndarray) -> PersistencePredictionResult:
        """Run persistence prediction and record wall-clock latency."""
        t0 = time.perf_counter()
        y_pred = self.predict(X)
        elapsed = time.perf_counter() - t0
        return PersistencePredictionResult(y_pred=y_pred, elapsed_seconds=elapsed)
