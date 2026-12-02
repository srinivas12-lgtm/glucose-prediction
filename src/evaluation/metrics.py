"""Regression evaluation metrics and subgroup breakdowns for Phase 4A glucose forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


METRIC_COLUMNS = ("n_samples", "mae", "rmse", "mse", "bias", "r2")


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MSE, mean prediction bias (`y_pred - y_true`), and R2.

    Bias sign convention: positive bias indicates systematic overprediction
    (`mean(y_pred - y_true) > 0`), negative bias indicates underprediction.
    """
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays")
    if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
        raise ValueError("Inputs must contain only finite values")

    err = yp - yt
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))

    ss_res = float(np.sum(err**2))
    yt_mean = float(np.mean(yt))
    ss_tot = float(np.sum((yt - yt_mean) ** 2))
    if yt.size < 2 or ss_tot <= 0.0:
        r2 = float("nan")
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    return {
        "n_samples": int(yt.size),
        "mae": mae,
        "rmse": rmse,
        "mse": mse,
        "bias": bias,
        "r2": r2,
    }


def evaluate_horizons(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
) -> dict[str, dict[str, float]]:
    """Compute regression metrics separately per forecast horizon."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yp.ndim != 2 or yt.shape != yp.shape:
        raise ValueError(f"Expected matching 2D arrays (N, H), got {yt.shape} and {yp.shape}")
    if yt.shape[1] != len(horizon_names):
        raise ValueError(
            f"Number of target columns ({yt.shape[1]}) does not match horizon_names ({len(horizon_names)})"
        )
    return {
        name: compute_regression_metrics(yt[:, idx], yp[:, idx])
        for idx, name in enumerate(horizon_names)
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metadata: pd.DataFrame | None = None,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
    min_patient_samples: int = 50,
) -> dict[str, Any]:
    """Compute overall, per-cohort, per-patient, and glycemic-zone metrics."""
    overall = evaluate_horizons(y_true, y_pred, horizon_names=horizon_names)
    result: dict[str, Any] = {"overall": overall, "by_cohort": {}, "by_patient": []}

    if metadata is None:
        return result
    if len(metadata) != len(y_true):
        raise ValueError(f"metadata length ({len(metadata)}) != y_true length ({len(y_true)})")

    if "cohort" in metadata.columns:
        cohorts = metadata["cohort"].astype(str).to_numpy()
        for cohort in sorted(np.unique(cohorts)):
            mask = cohorts == cohort
            result["by_cohort"][cohort] = evaluate_horizons(
                y_true[mask], y_pred[mask], horizon_names=horizon_names
            )

    if "pseudo_patient_id" in metadata.columns:
        patient_rows: list[dict[str, Any]] = []
        pids = metadata["pseudo_patient_id"].astype(str).to_numpy()
        has_cohort = "cohort" in metadata.columns
        for pid in sorted(np.unique(pids)):
            mask = pids == pid
            n_pt = int(mask.sum())
            cohort_val = str(metadata.loc[mask, "cohort"].iloc[0]) if has_cohort else "UNKNOWN"
            h_metrics = evaluate_horizons(y_true[mask], y_pred[mask], horizon_names=horizon_names)
            row: dict[str, Any] = {
                "pseudo_patient_id": pid,
                "cohort": cohort_val,
                "n_samples": n_pt,
                "sufficient_samples": n_pt >= min_patient_samples,
            }
            for h_name in horizon_names:
                for metric_key in ("mae", "rmse", "mse", "bias", "r2"):
                    row[f"{h_name}_{metric_key}"] = h_metrics[h_name][metric_key]
            patient_rows.append(row)
        result["by_patient"] = patient_rows

    result["by_glycemic_zone"] = evaluate_glycemic_zones(
        y_true, y_pred, horizon_names=horizon_names
    )
    return result


def evaluate_glycemic_zones(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
) -> dict[str, dict[str, dict[str, float]]]:
    """Stratify horizon errors by actual target glucose zone (<70, 70-180, >180 mg/dL)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    zones = {
        "hypoglycemia_lt_70": lambda arr: arr < 70.0,
        "in_range_70_180": lambda arr: (arr >= 70.0) & (arr <= 180.0),
        "hyperglycemia_gt_180": lambda arr: arr > 180.0,
    }
    out: dict[str, dict[str, dict[str, float]]] = {}
    for idx, h_name in enumerate(horizon_names):
        out[h_name] = {}
        col_true = yt[:, idx]
        col_pred = yp[:, idx]
        for z_name, pred_fn in zones.items():
            mask = pred_fn(col_true)
            if int(mask.sum()) == 0:
                continue
            out[h_name][z_name] = compute_regression_metrics(col_true[mask], col_pred[mask])
    return out
