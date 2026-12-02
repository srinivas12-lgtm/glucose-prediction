"""Privacy-safe matplotlib visualizations for Phase 4A model evaluation."""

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


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    output_path: str | Path,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
    max_points: int = 4000,
    seed: int = 42,
) -> Path:
    """Save 2x2 grid comparing actual vs predicted glucose for Persistence and Chronos-2."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    model_names = list(preds_by_model.keys())
    n_models = len(model_names)
    n_horizons = len(horizon_names)

    rng = np.random.default_rng(seed)
    if len(y_true) > max_points:
        sample_idx = np.sort(rng.choice(len(y_true), size=max_points, replace=False))
    else:
        sample_idx = np.arange(len(y_true))

    fig, axes = plt.subplots(
        n_horizons,
        n_models,
        figsize=(5.5 * n_models, 4.8 * n_horizons),
        squeeze=False,
    )
    vmin = float(min(y_true.min(), *(p.min() for p in preds_by_model.values())))
    vmax = float(max(y_true.max(), *(p.max() for p in preds_by_model.values())))
    pad = 10.0

    for h_idx, h_name in enumerate(horizon_names):
        yt = y_true[sample_idx, h_idx]
        for m_idx, m_name in enumerate(model_names):
            ax = axes[h_idx][m_idx]
            yp = preds_by_model[m_name][sample_idx, h_idx]
            ax.scatter(yt, yp, s=8, alpha=0.25, color="#1f77b4" if m_idx == 0 else "#d62728", edgecolors="none")
            ax.plot([vmin - pad, vmax + pad], [vmin - pad, vmax + pad], "k--", linewidth=1.2, label="Identity (y = x)")
            ax.set_xlim(vmin - pad, vmax + pad)
            ax.set_ylim(vmin - pad, vmax + pad)
            ax.set_title(f"{m_name} — {h_name} Horizon")
            ax.set_xlabel("Actual CGM (mg/dL)")
            ax.set_ylabel("Predicted CGM (mg/dL)")
            ax.grid(alpha=0.25)
            ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Actual vs. Predicted Glucose (Test Split Sample)", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_error_distributions(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    output_path: str | Path,
    horizon_names: tuple[str, ...] = ("30m", "60m"),
) -> Path:
    """Save residual error (y_pred - y_true) histograms for each horizon."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(horizon_names), figsize=(6.2 * len(horizon_names), 4.5), squeeze=False)
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    for h_idx, h_name in enumerate(horizon_names):
        ax = axes[0][h_idx]
        bin_edges = np.linspace(-120.0, 120.0, 61)
        for m_idx, (m_name, y_pred) in enumerate(preds_by_model.items()):
            err = y_pred[:, h_idx] - y_true[:, h_idx]
            err_clip = np.clip(err, -120.0, 120.0)
            ax.hist(
                err_clip,
                bins=bin_edges,
                density=True,
                alpha=0.45,
                color=colors[m_idx % len(colors)],
                label=f"{m_name} (SD={np.std(err):.1f})",
            )
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(f"Prediction Error Distribution — {h_name}")
        ax.set_xlabel("Residual Error: Predicted - Actual (mg/dL, clipped [-120, 120])")
        ax.set_ylabel("Density")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison_bars(
    metrics_by_model: dict[str, dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save bar chart comparing MAE and RMSE overall and by T1DM/T2DM cohort."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    groups = [("Overall", "overall", None), ("T1DM", "by_cohort", "T1DM"), ("T2DM", "by_cohort", "T2DM")]
    model_names = list(metrics_by_model.keys())
    horizons = ("30m", "60m")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(groups))
    width = 0.18
    palette = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]

    for ax_idx, metric_key in enumerate(("mae", "rmse")):
        ax = axes[ax_idx]
        bar_i = 0
        for h_name in horizons:
            for m_name in model_names:
                vals = []
                for _, scope, key in groups:
                    block = metrics_by_model[m_name][scope]
                    sub = block if key is None else block[key]
                    vals.append(sub[h_name][metric_key])
                offset = (bar_i - 1.5) * width
                bars = ax.bar(x + offset, vals, width, label=f"{m_name} ({h_name})", color=palette[bar_i % len(palette)])
                for bar in bars:
                    val = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=7)
                bar_i += 1
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylabel(f"{metric_key.upper()} (mg/dL)")
        ax.set_title(f"{metric_key.upper()} Comparison Across Cohorts & Horizons")
        _, y_top = ax.get_ylim()
        ax.set_ylim(0.0, y_top * 1.24)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_representative_trajectories(
    X: np.ndarray,
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    output_path: str | Path,
    quantiles_low_high: tuple[np.ndarray, np.ndarray] | None = None,
) -> Path:
    """Plot representative T1DM & T2DM trajectories (lookback history + 30m/60m forecasts)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Pick up to 4 diverse test anchors: 2 T1DM (e.g. changing vs stable/high) and 2 T2DM
    selected_indices: list[int] = []
    for cohort in ("T1DM", "T2DM"):
        c_idx = np.where(metadata["cohort"].astype(str).to_numpy() == cohort)[0]
        if len(c_idx) == 0:
            continue
        anchor_cgm = X[c_idx, -1, 0]
        abs_60_move = np.abs(y_true[c_idx, 1] - anchor_cgm)
        # Pick 25th percentile move (moderate/stable) and 85th percentile move (dynamic excursion)
        order = np.argsort(abs_60_move)
        selected_indices.append(int(c_idx[order[int(0.25 * (len(order) - 1))]]))
        selected_indices.append(int(c_idx[order[int(0.85 * (len(order) - 1))]]))

    n_panels = max(1, len(selected_indices))
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), squeeze=False)
    hist_steps = X.shape[1]
    hist_mins = np.arange(-hist_steps + 1, 1) * 15.0
    fut_mins = np.array([30.0, 60.0])

    for panel_idx in range(4):
        ax = axes[panel_idx // 2][panel_idx % 2]
        if panel_idx >= n_panels:
            ax.axis("off")
            continue
        row_idx = selected_indices[panel_idx]
        hist_vals = X[row_idx, :, 0]
        true_vals = y_true[row_idx]
        anchor_val = hist_vals[-1]

        ax.plot(hist_mins, hist_vals, "o-", color="#222222", markersize=3, linewidth=1.4, label="CGM History")
        ax.plot([0.0, 30.0, 60.0], [anchor_val, true_vals[0], true_vals[1]], "o-", color="#2ca02c", linewidth=1.8, label="Actual Future")

        styles = {"Persistence": ("--", "#4c72b0"), "Chronos-2": ("s-", "#d62728")}
        for m_name, y_pred in preds_by_model.items():
            ls, col = styles.get(m_name, ("^-", "#9467bd"))
            ax.plot([0.0, 30.0, 60.0], [anchor_val, y_pred[row_idx, 0], y_pred[row_idx, 1]], ls, color=col, markersize=4, linewidth=1.6, label=m_name)

        if quantiles_low_high is not None:
            q_low, q_high = quantiles_low_high
            ax.fill_between(
                fut_mins,
                q_low[row_idx],
                q_high[row_idx],
                color="#d62728",
                alpha=0.14,
                label="Chronos-2 q10-q90",
            )

        ax.axvline(0.0, color="gray", linestyle=":", linewidth=1.0)
        pid = metadata.iloc[row_idx]["pseudo_patient_id"]
        cohort = metadata.iloc[row_idx]["cohort"]
        ax.set_title(f"{cohort} | {pid} (Anchor #{row_idx})")
        ax.set_xlabel("Minutes Relative to Anchor (t = 0)")
        ax.set_ylabel("Glucose (mg/dL)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="best")

    fig.suptitle("Representative CGM Trajectories — Model A Test Split (Pseudonymous IDs)", fontsize=12.5, y=0.995)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_context_length_comparison(
    context_results: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot MAE/RMSE across candidate context lengths for Persistence vs Chronos-2."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    steps = [r["lookback_steps"] for r in context_results]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for ax, metric_key in zip(axes, ("mae", "rmse")):
        for h_name, ls in (("30m", "-"), ("60m", "--")):
            p_vals = [r["persistence"]["overall"][h_name][metric_key] for r in context_results]
            c_vals = [r["chronos2"]["overall"][h_name][metric_key] for r in context_results]
            ax.plot(steps, p_vals, marker="o", linestyle=ls, color="#4c72b0", label=f"Persistence {h_name}")
            ax.plot(steps, c_vals, marker="s", linestyle=ls, color="#d62728", label=f"Chronos-2 {h_name}")
        ax.set_xticks(steps)
        ax.set_xticklabels([f"{s} ({s*15}m)" for s in steps])
        ax.set_xlabel("Lookback Context Length")
        ax.set_ylabel(f"{metric_key.upper()} (mg/dL)")
        ax.set_title(f"Context Length Sensitivity — {metric_key.upper()}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
