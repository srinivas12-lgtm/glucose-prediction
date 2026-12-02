"""Integration test verifying end-to-end Phase 4B LoRA fit, reload, and 3-way eval."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import evaluate_predictions
from src.evaluation.phase4b_evaluator import (
    compute_prediction_constraint_stats,
    patient_cluster_bootstrap_ci,
    plot_per_patient_mae_comparison,
    plot_three_way_metric_comparison,
    plot_training_loss_curves,
)
from src.models.chronos2_forecaster import Chronos2ZeroShotForecaster
from src.models.persistence import PersistenceBaseline
from src.training.chronos2_finetuning import run_chronos2_lora_finetuning


def test_end_to_end_lora_fit_reload_and_three_way_evaluation(tmp_path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    with open("configs/chronos2_lora.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Synthetic continuous series (length >= 20) and 20-step val/test windows
    train_series = [
        (110.0 + 15.0 * np.sin(np.linspace(0, 6, 40))).astype(np.float32),
        (145.0 + 10.0 * np.cos(np.linspace(0, 5, 36))).astype(np.float32),
    ]
    val_windows = np.stack(
        [
            np.linspace(100.0, 140.0, 20, dtype=np.float32),
            np.linspace(160.0, 120.0, 20, dtype=np.float32),
        ],
        axis=0,
    )[:, None, :]

    res = run_chronos2_lora_finetuning(
        train_series=train_series,
        validation_windows=val_windows,
        cfg=cfg,
        output_dir=tmp_path / "run",
        local_files_only=True,
        allow_cpu_smoke=True,
        num_steps_override=2,
    )
    assert res.trainable_params == 1_206_912
    assert res.total_params == 120_684_576
    assert 0.99 < res.trainable_pct < 1.01
    assert (res.adapter_dir / "adapter_config.json").exists()
    assert (res.adapter_dir / "adapter_model.safetensors").exists()
    assert res.best_eval_loss is not None

    # Evaluate on tiny synthetic locked test split using reloaded adapter
    test_X = val_windows[:, 0, :16][:, :, None]
    test_y = val_windows[:, 0, [17, 19]]
    meta = pd.DataFrame({"cohort": ["T1DM", "T2DM"], "pseudo_patient_id": ["T1_a", "T2_b"]})

    y_p = PersistenceBaseline(n_horizons=2).predict(test_X)
    zs = Chronos2ZeroShotForecaster(model_id="amazon/chronos-2", device="cpu", batch_size=2, local_files_only=True)
    y_z = zs.predict(test_X).y_pred
    ft = Chronos2ZeroShotForecaster(model_id=str(res.adapter_dir), device="cpu", batch_size=2, local_files_only=True)
    y_l = ft.predict(test_X).y_pred

    preds = {"Persistence": y_p, "Chronos-2 Zero-Shot": y_z, "Chronos-2 LoRA": y_l}
    metrics_map = {k: evaluate_predictions(test_y, v, metadata=meta, min_patient_samples=1) for k, v in preds.items()}
    ci = patient_cluster_bootstrap_ci(test_y, preds, meta["pseudo_patient_id"], n_resamples=20, seed=42)
    c_stats = compute_prediction_constraint_stats(y_l)

    assert ci["n_patients"] == 2
    assert c_stats["total_predictions"] == 4

    vis = tmp_path / "vis"
    for p in (
        plot_three_way_metric_comparison(metrics_map, "mae", vis / "mae.png"),
        plot_three_way_metric_comparison(metrics_map, "rmse", vis / "rmse.png"),
        plot_training_loss_curves(res.training_history, vis / "loss.png"),
        plot_per_patient_mae_comparison(metrics_map, vis / "pts.png"),
    ):
        assert p.exists() and p.stat().st_size > 1000
