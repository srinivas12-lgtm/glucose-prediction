"""Phase 4A comparative evaluation orchestration for Persistence vs Chronos-2 zero-shot."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_predictions


def compare_model_metrics(
    persistence_metrics: dict[str, Any],
    chronos_metrics: dict[str, Any],
    y_true: np.ndarray,
    y_pred_persistence: np.ndarray,
    y_pred_chronos: np.ndarray,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
) -> dict[str, Any]:
    """Compare Chronos-2 zero-shot against Persistence on identical test anchors."""
    if y_pred_persistence.shape != y_pred_chronos.shape or y_pred_persistence.shape != y_true.shape:
        raise ValueError("All prediction and ground-truth arrays must have identical shapes")

    comparison: dict[str, Any] = {"overall": {}, "by_cohort": {}}
    for idx, h_name in enumerate(horizon_names):
        p_m = persistence_metrics["overall"][h_name]
        c_m = chronos_metrics["overall"][h_name]
        err_p = np.abs(y_pred_persistence[:, idx] - y_true[:, idx])
        err_c = np.abs(y_pred_chronos[:, idx] - y_true[:, idx])

        comparison["overall"][h_name] = {
            "persistence_mae": p_m["mae"],
            "chronos2_mae": c_m["mae"],
            "mae_delta": float(c_m["mae"] - p_m["mae"]),
            "mae_improvement_pct": float((p_m["mae"] - c_m["mae"]) / p_m["mae"] * 100.0),
            "persistence_rmse": p_m["rmse"],
            "chronos2_rmse": c_m["rmse"],
            "rmse_delta": float(c_m["rmse"] - p_m["rmse"]),
            "rmse_improvement_pct": float((p_m["rmse"] - c_m["rmse"]) / p_m["rmse"] * 100.0),
            "persistence_bias": p_m["bias"],
            "chronos2_bias": c_m["bias"],
            "persistence_r2": p_m["r2"],
            "chronos2_r2": c_m["r2"],
            "chronos2_win_rate_pct": float(np.mean(err_c < err_p) * 100.0),
            "tie_rate_pct": float(np.mean(err_c == err_p) * 100.0),
        }

    for cohort in sorted(
        set(persistence_metrics.get("by_cohort", {}).keys())
        & set(chronos_metrics.get("by_cohort", {}).keys())
    ):
        comparison["by_cohort"][cohort] = {}
        for h_name in horizon_names:
            p_c = persistence_metrics["by_cohort"][cohort][h_name]
            c_c = chronos_metrics["by_cohort"][cohort][h_name]
            comparison["by_cohort"][cohort][h_name] = {
                "n_samples": p_c["n_samples"],
                "persistence_mae": p_c["mae"],
                "chronos2_mae": c_c["mae"],
                "mae_improvement_pct": float((p_c["mae"] - c_c["mae"]) / p_c["mae"] * 100.0),
                "persistence_rmse": p_c["rmse"],
                "chronos2_rmse": c_c["rmse"],
                "rmse_improvement_pct": float((p_c["rmse"] - c_c["rmse"]) / p_c["rmse"] * 100.0),
                "persistence_r2": p_c["r2"],
                "chronos2_r2": c_c["r2"],
            }

    return comparison


def build_patient_comparison_rows(
    persistence_metrics: dict[str, Any],
    chronos_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Join per-patient Persistence and Chronos-2 metrics on pseudo_patient_id."""
    p_map = {row["pseudo_patient_id"]: row for row in persistence_metrics.get("by_patient", [])}
    c_map = {row["pseudo_patient_id"]: row for row in chronos_metrics.get("by_patient", [])}
    rows: list[dict[str, Any]] = []
    for pid in sorted(set(p_map.keys()) & set(c_map.keys())):
        pr = p_map[pid]
        cr = c_map[pid]
        rows.append(
            {
                "pseudo_patient_id": pid,
                "cohort": cr["cohort"],
                "n_samples": cr["n_samples"],
                "persistence_30m_mae": pr["30m_mae"],
                "chronos2_30m_mae": cr["30m_mae"],
                "improvement_30m_mae_pct": float((pr["30m_mae"] - cr["30m_mae"]) / pr["30m_mae"] * 100.0),
                "persistence_60m_mae": pr["60m_mae"],
                "chronos2_60m_mae": cr["60m_mae"],
                "improvement_60m_mae_pct": float((pr["60m_mae"] - cr["60m_mae"]) / pr["60m_mae"] * 100.0),
                "persistence_60m_rmse": pr["60m_rmse"],
                "chronos2_60m_rmse": cr["60m_rmse"],
                "persistence_60m_r2": pr["60m_r2"],
                "chronos2_60m_r2": cr["60m_r2"],
            }
        )
    return rows


def evaluate_both_models_on_split(
    X: np.ndarray,
    y_true: np.ndarray,
    metadata: pd.DataFrame | None,
    persistence_model: Any,
    chronos_forecaster: Any,
    min_patient_samples: int = 50,
    chunk_size: int | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Run both Persistence and Chronos-2 on identical `(X, y_true)` and return full comparison."""
    p_res = persistence_model.predict_timed(X)
    c_res = chronos_forecaster.predict(X, chunk_size=chunk_size, progress_callback=progress_callback)

    p_metrics = evaluate_predictions(y_true, p_res.y_pred, metadata=metadata, min_patient_samples=min_patient_samples)
    c_metrics = evaluate_predictions(y_true, c_res.y_pred, metadata=metadata, min_patient_samples=min_patient_samples)
    comparison = compare_model_metrics(p_metrics, c_metrics, y_true, p_res.y_pred, c_res.y_pred)
    patient_comparison = build_patient_comparison_rows(p_metrics, c_metrics)

    return {
        "persistence_result": p_res,
        "chronos_result": c_res,
        "persistence_metrics": p_metrics,
        "chronos_metrics": c_metrics,
        "comparison": comparison,
        "patient_comparison": patient_comparison,
    }
