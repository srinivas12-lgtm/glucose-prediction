"""Chronos-2 zero-shot wrapper for strict Model A univariate CGM forecasting."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Chronos2PredictionResult:
    """Container for Chronos-2 zero-shot point and quantile forecasts."""

    y_pred: np.ndarray
    y_pred_full_steps: np.ndarray
    q_low: np.ndarray | None
    q_high: np.ndarray | None
    elapsed_seconds: float
    device: str
    input_shape: tuple[int, ...]
    raw_output_step_shape: tuple[int, ...]
    samples_per_second: float


def resolve_device(device: str = "auto") -> str:
    """Resolve runtime device (`cuda` if available when `auto`, else `cpu`)."""
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class Chronos2ZeroShotForecaster:
    """Strict zero-shot wrapper around Hugging Face `amazon/chronos-2` (`Chronos2Pipeline`)."""

    def __init__(
        self,
        model_id: str = "amazon/chronos-2",
        device: str = "auto",
        batch_size: int = 64,
        prediction_length: int = 4,
        horizon_step_indices: tuple[int, int] = (1, 3),
        quantile_levels: tuple[float, ...] = (0.1, 0.5, 0.9),
        cross_learning: bool = False,
        pipeline: Any | None = None,
        local_files_only: bool = False,
    ) -> None:
        if 0.5 not in quantile_levels:
            raise ValueError("quantile_levels must include 0.5 for median point forecasts")
        if prediction_length < max(horizon_step_indices) + 1:
            raise ValueError(
                f"prediction_length ({prediction_length}) must exceed max(horizon_step_indices) ({max(horizon_step_indices)})"
            )

        self.model_id = model_id
        self.requested_device = device
        self.batch_size = int(batch_size)
        self.prediction_length = int(prediction_length)
        self.horizon_step_indices = tuple(int(i) for i in horizon_step_indices)
        self.quantile_levels = list(float(q) for q in quantile_levels)
        self.cross_learning = bool(cross_learning)
        self.local_files_only = bool(local_files_only)

        if pipeline is not None:
            self.pipeline = pipeline
            self.device = getattr(getattr(pipeline, "model", None), "device", "mock")
            self.device = str(self.device)
        else:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            if self.local_files_only:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from chronos import Chronos2Pipeline

            self.device = resolve_device(device)
            kwargs: dict[str, Any] = {"device_map": self.device}
            if self.local_files_only:
                kwargs["local_files_only"] = True
            self.pipeline = Chronos2Pipeline.from_pretrained(model_id, **kwargs)
            inner_model = getattr(self.pipeline, "model", None)
            if inner_model is not None and hasattr(inner_model, "eval"):
                inner_model.eval()

    @staticmethod
    def prepare_univariate_inputs(X: np.ndarray) -> np.ndarray:
        """Convert `(N, L)` or `(N, L, 1)` Model A CGM arrays into `(N, 1, L)` float32."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[2] != 1:
                raise ValueError(
                    f"Chronos2ZeroShotForecaster requires strict Model A univariate CGM input (C=1), got {arr.shape}"
                )
            arr_3d = np.transpose(arr, (0, 2, 1))
        elif arr.ndim == 2:
            arr_3d = arr[:, None, :]
        else:
            raise ValueError(f"Expected 2D or 3D input array, got shape {arr.shape}")

        if arr_3d.shape[0] == 0 or arr_3d.shape[2] < 1:
            raise ValueError(f"Input must have N >= 1 and L >= 1, got {arr.shape}")
        if not np.all(np.isfinite(arr_3d)):
            raise ValueError("Input CGM sequences contain non-finite values")
        return np.ascontiguousarray(arr_3d, dtype=np.float32)

    def predict(
        self,
        X: np.ndarray,
        chunk_size: int | None = None,
        progress_callback: Any | None = None,
    ) -> Chronos2PredictionResult:
        """Generate zero-shot 30m and 60m point (0.5 quantile) and interval forecasts."""
        import torch

        inputs = self.prepare_univariate_inputs(X)
        n_samples = inputs.shape[0]
        effective_chunk = int(chunk_size) if chunk_size is not None else n_samples
        if effective_chunk < 1:
            raise ValueError("chunk_size must be >= 1")

        med_idx = self.quantile_levels.index(0.5)
        low_idx = 0 if len(self.quantile_levels) >= 3 else None
        high_idx = len(self.quantile_levels) - 1 if len(self.quantile_levels) >= 3 else None

        full_steps_chunks: list[np.ndarray] = []
        q_low_chunks: list[np.ndarray] = []
        q_high_chunks: list[np.ndarray] = []
        raw_elem_shape: tuple[int, ...] = ()

        t0 = time.perf_counter()
        with torch.no_grad():
            for start in range(0, n_samples, effective_chunk):
                end = min(start + effective_chunk, n_samples)
                batch_inputs = inputs[start:end]
                quantiles_list, median_list = self.pipeline.predict_quantiles(
                    batch_inputs,
                    prediction_length=self.prediction_length,
                    quantile_levels=self.quantile_levels,
                    batch_size=self.batch_size,
                    cross_learning=self.cross_learning,
                )
                if len(median_list) != (end - start):
                    raise RuntimeError(
                        f"Chronos-2 output length mismatch: expected {end - start}, got {len(median_list)}"
                    )
                if not raw_elem_shape and len(quantiles_list) > 0:
                    raw_elem_shape = tuple(quantiles_list[0].shape)

                # Each median element has shape (1, prediction_length); squeeze variate dim 0
                med_np = np.stack(
                    [np.asarray(m.detach().cpu().numpy(), dtype=np.float32)[0] for m in median_list],
                    axis=0,
                )
                if med_np.shape != (end - start, self.prediction_length):
                    raise RuntimeError(f"Unexpected stacked median shape: {med_np.shape}")

                q_np = np.stack(
                    [np.asarray(q.detach().cpu().numpy(), dtype=np.float32)[0] for q in quantiles_list],
                    axis=0,
                )
                # Verify median matches q[..., med_idx]
                if not np.allclose(med_np, q_np[:, :, med_idx], atol=1e-4, rtol=1e-4):
                    raise RuntimeError("Chronos-2 median output disagreed with 0.5 quantile slice")

                full_steps_chunks.append(med_np)
                if low_idx is not None and high_idx is not None:
                    q_low_chunks.append(q_np[:, self.horizon_step_indices, low_idx])
                    q_high_chunks.append(q_np[:, self.horizon_step_indices, high_idx])

                if progress_callback is not None:
                    progress_callback(end, n_samples, time.perf_counter() - t0)

        elapsed = time.perf_counter() - t0
        y_pred_full = np.concatenate(full_steps_chunks, axis=0).astype(np.float32)
        y_pred = y_pred_full[:, self.horizon_step_indices].astype(np.float32)
        q_low = np.concatenate(q_low_chunks, axis=0).astype(np.float32) if q_low_chunks else None
        q_high = np.concatenate(q_high_chunks, axis=0).astype(np.float32) if q_high_chunks else None

        if not np.all(np.isfinite(y_pred)):
            raise RuntimeError("Chronos-2 generated non-finite predictions")

        return Chronos2PredictionResult(
            y_pred=y_pred,
            y_pred_full_steps=y_pred_full,
            q_low=q_low,
            q_high=q_high,
            elapsed_seconds=elapsed,
            device=self.device,
            input_shape=tuple(inputs.shape),
            raw_output_step_shape=raw_elem_shape,
            samples_per_second=float(n_samples / elapsed) if elapsed > 0 else 0.0,
        )
