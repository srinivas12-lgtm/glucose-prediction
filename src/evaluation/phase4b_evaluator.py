"""Phase 4B 3-way evaluation, patient-cluster bootstrap CIs, constraint audits, and charts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_config"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_predictions


def compute_prediction_constraint_stats(
    y_pred: np.ndarray,
    sensor_floor_mg_dl: float = 39.6,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
) -> dict[str, Any]:
    """Report negative count, below-sensor-floor count, and min/max without clipping.

    Uses consistent ``float32`` precision for ``sensor_floor_mg_dl`` so exact
    ``float32(39.6)`` values are not miscounted as strictly below the sensor floor.
    """
    arr = np.asarray(y_pred, dtype=np.float32)
    zero_f32 = np.float32(0.0)
    floor_f32 = np.float32(sensor_floor_mg_dl)
    out: dict[str, Any] = {
        "total_predictions": int(arr.size),
        "n_negative": int((arr < zero_f32).sum()),
        "n_below_sensor_floor": int((arr < floor_f32).sum()),
        "pred_min_mg_dl": float(arr.min()),
        "pred_max_mg_dl": float(arr.max()),
        "by_horizon": {},
    }
    for idx, h_name in enumerate(horizon_names):
        col = arr[:, idx]
        out["by_horizon"][h_name] = {
            "n_samples": int(col.size),
            "n_negative": int((col < zero_f32).sum()),
            "n_below_sensor_floor": int((col < floor_f32).sum()),
            "pred_min_mg_dl": float(col.min()),
            "pred_max_mg_dl": float(col.max()),
        }
    return out


def compute_nonnegative_postprocessing_experiment(
    y_true: np.ndarray,
    y_pred_raw: np.ndarray,
    metadata: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate strictly separate nonnegative clamping experiment `np.maximum(y_pred, 0.0)`."""
    clipped = np.maximum(np.asarray(y_pred_raw, dtype=np.float32), 0.0)
    raw_metrics = evaluate_predictions(y_true, y_pred_raw, metadata=metadata)
    clipped_metrics = evaluate_predictions(y_true, clipped, metadata=metadata)
    return {
        "n_clamped_values": int((y_pred_raw < 0.0).sum()),
        "raw_overall": raw_metrics["overall"],
        "nonnegative_overall": clipped_metrics["overall"],
    }


def patient_cluster_bootstrap_ci(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    patient_ids: np.ndarray | pd.Series,
    n_resamples: int = 1000,
    seed: int = 42,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
    baseline_key: str = "Chronos-2 Zero-Shot",
    candidate_key: str = "Chronos-2 LoRA",
) -> dict[str, Any]:
    """Compute patient-cluster 95% bootstrap CIs treating patients as independent units."""
    pids = np.asarray(patient_ids, dtype=str)
    unique_pids = np.unique(pids)
    n_patients = len(unique_pids)
    if n_patients < 2:
        return {"n_patients": int(n_patients), "n_resamples": 0, "models": {}, "paired_delta": {}}

    # Pre-aggregate sufficient statistics per patient for fast exact bootstrap
    patient_indices = [np.where(pids == pid)[0] for pid in unique_pids]
    patient_n = np.array([len(idx) for idx in patient_indices], dtype=np.float64)

    stats_by_model: dict[str, dict[str, np.ndarray]] = {}
    for m_name, y_pred in preds_by_model.items():
        err = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
        abs_e = np.abs(err)
        sq_e = err**2
        stats_by_model[m_name] = {
            "abs": np.vstack([abs_e[idx].sum(axis=0) for idx in patient_indices]),
            "sq": np.vstack([sq_e[idx].sum(axis=0) for idx in patient_indices]),
            "bias": np.vstack([err[idx].sum(axis=0) for idx in patient_indices]),
        }

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_patients, size=(n_resamples, n_patients))
    denom = patient_n[draws].sum(axis=1)[:, None]  # (B, 1)

    model_ci: dict[str, Any] = {}
    boot_cache: dict[str, dict[str, np.ndarray]] = {}
    for m_name, st in stats_by_model.items():
        mae_b = st["abs"][draws].sum(axis=1) / denom  # (B, H)
        rmse_b = np.sqrt(st["sq"][draws].sum(axis=1) / denom)  # (B, H)
        bias_b = st["bias"][draws].sum(axis=1) / denom  # (B, H)
        boot_cache[m_name] = {"mae": mae_b, "rmse": rmse_b, "bias": bias_b}
        model_ci[m_name] = {}
        for h_idx, h_name in enumerate(horizon_names):
            model_ci[m_name][h_name] = {
                "mae_ci95": [float(np.percentile(mae_b[:, h_idx], 2.5)), float(np.percentile(mae_b[:, h_idx], 97.5))],
                "rmse_ci95": [float(np.percentile(rmse_b[:, h_idx], 2.5)), float(np.percentile(rmse_b[:, h_idx], 97.5))],
                "bias_ci95": [float(np.percentile(bias_b[:, h_idx], 2.5)), float(np.percentile(bias_b[:, h_idx], 97.5))],
            }

    paired_delta: dict[str, Any] = {}
    if baseline_key in boot_cache and candidate_key in boot_cache:
        for h_idx, h_name in enumerate(horizon_names):
            d_mae = boot_cache[candidate_key]["mae"][:, h_idx] - boot_cache[baseline_key]["mae"][:, h_idx]
            d_rmse = boot_cache[candidate_key]["rmse"][:, h_idx] - boot_cache[baseline_key]["rmse"][:, h_idx]
            paired_delta[h_name] = {
                "delta_mae_mean": float(np.mean(d_mae)),
                "delta_mae_ci95": [float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))],
                "delta_rmse_mean": float(np.mean(d_rmse)),
                "delta_rmse_ci95": [float(np.percentile(d_rmse, 2.5)), float(np.percentile(d_rmse, 97.5))],
            }

    return {
        "n_patients": int(n_patients),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "models": model_ci,
        "paired_delta": paired_delta,
    }


def plot_three_way_metric_comparison(
    metrics_by_model: dict[str, dict[str, Any]],
    metric_key: str,
    output_path: str | Path,
) -> Path:
    """Plot grouped bar chart comparing Persistence, Zero-Shot, and LoRA Fine-Tuned."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    groups = [("Overall", "overall", None), ("T1DM (n=2)", "by_cohort", "T1DM"), ("T2DM (n=15)", "by_cohort", "T2DM")]
    model_names = list(metrics_by_model.keys())
    colors = ["#4c72b0", "#dd8452", "#2ca02c"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    x = np.arange(len(groups))
    width = 0.24

    for ax, h_name in zip(axes, ("30m", "60m")):
        for m_idx, m_name in enumerate(model_names):
            vals = []
            for _, scope, key in groups:
                block = metrics_by_model[m_name][scope]
                sub = block if key is None else block[key]
                vals.append(sub[h_name][metric_key])
            offset = (m_idx - (len(model_names) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width, label=m_name, color=colors[m_idx % len(colors)])
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylabel(f"{metric_key.upper()} (mg/dL)")
        ax.set_title(f"{h_name} Horizon — {metric_key.upper()}")
        _, y_top = ax.get_ylim()
        ax.set_ylim(0.0, y_top * 1.22)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"Persistence vs. Chronos-2 Zero-Shot vs. Chronos-2 LoRA ({metric_key.upper()})", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_loss_curves(history: list[dict[str, Any]], output_path: str | Path) -> Path:
    """Plot step-level training loss and validation eval_loss curves."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    train_pts = [(h["step"], h["loss"]) for h in history if "loss" in h and "step" in h]
    eval_pts = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h and "step" in h]

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    if train_pts:
        ax.plot([p[0] for p in train_pts], [p[1] for p in train_pts], "o-", color="#1f77b4", label="Training Loss")
    if eval_pts:
        ax.plot([p[0] for p in eval_pts], [p[1] for p in eval_pts], "s-", color="#d62728", label="Validation Loss")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Quantile Loss")
    ax.set_title("Chronos-2 LoRA Training & Validation Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_patient_mae_comparison(
    metrics_by_model: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot per-patient 30m and 60m MAE comparison across all unseen test patients."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model_names = list(metrics_by_model.keys())
    first_rows = metrics_by_model[model_names[0]]["by_patient"]
    pids = [r["pseudo_patient_id"] for r in first_rows]
    maps = {
        m_name: {r["pseudo_patient_id"]: r for r in m_data["by_patient"]}
        for m_name, m_data in metrics_by_model.items()
    }

    fig, axes = plt.subplots(2, 1, figsize=(13.0, 8.0), sharex=True)
    x = np.arange(len(pids))
    width = 0.25
    colors = ["#4c72b0", "#dd8452", "#2ca02c"]

    for ax, h_name in zip(axes, ("30m", "60m")):
        for m_idx, m_name in enumerate(model_names):
            vals = [maps[m_name][pid][f"{h_name}_mae"] for pid in pids]
            offset = (m_idx - (len(model_names) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width, label=m_name, color=colors[m_idx % len(colors)])
        ax.set_ylabel(f"{h_name} MAE (mg/dL)")
        ax.set_title(f"Per-Patient {h_name} MAE Comparison (Pseudonymous IDs)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(pids, rotation=35, ha="right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
