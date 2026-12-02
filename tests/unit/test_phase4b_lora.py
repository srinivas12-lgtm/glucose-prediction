"""Unit tests for Phase 4B LoRA safeguards, constraint audits, and cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from src.evaluation.phase4b_evaluator import (
    compute_nonnegative_postprocessing_experiment,
    compute_prediction_constraint_stats,
    patient_cluster_bootstrap_ci,
)
from src.training.chronos2_finetuning import (
    LoRAActivationError,
    MissingGPUError,
    run_chronos2_lora_finetuning,
    verify_peft_and_targets,
    verify_trained_lora_pipeline,
)


def test_peft_available_and_invalid_targets_rejected() -> None:
    import peft  # noqa: F401
    import torch.nn as nn

    tiny = nn.Sequential(nn.Linear(4, 4))
    with pytest.raises(LoRAActivationError, match="not found"):
        verify_peft_and_targets(tiny, ["self_attention.q"])


def test_verify_trained_lora_pipeline_rejects_non_peft_model(tmp_path) -> None:
    import torch.nn as nn

    class FakePipe:
        model = nn.Linear(4, 4)

    with pytest.raises(LoRAActivationError, match="Expected PeftModel"):
        verify_trained_lora_pipeline(FakePipe(), tmp_path)


def test_gpu_guardrail_blocks_full_training_on_cpu_when_no_cuda(monkeypatch, tmp_path) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with open("configs/chronos2_lora.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_series = [np.linspace(100.0, 140.0, 30, dtype=np.float32)]
    val_windows = np.linspace(100.0, 140.0, 20, dtype=np.float32)[None, None, :]
    with pytest.raises(MissingGPUError, match="Google Colab"):
        run_chronos2_lora_finetuning(
            train_series=train_series,
            validation_windows=val_windows,
            cfg=cfg,
            output_dir=tmp_path,
            allow_cpu_smoke=False,
        )


def test_prediction_constraints_and_nonnegative_experiment_keep_primary_raw() -> None:
    y_true = np.array([[100.0, 110.0], [50.0, 45.0]], dtype=np.float32)
    y_pred_raw = np.array([[-5.0, 30.0], [40.0, 50.0]], dtype=np.float32)

    stats = compute_prediction_constraint_stats(y_pred_raw, sensor_floor_mg_dl=39.6)
    assert stats["n_negative"] == 1
    assert stats["n_below_sensor_floor"] == 2  # -5.0 and 30.0
    assert stats["pred_min_mg_dl"] == pytest.approx(-5.0)
    assert stats["pred_max_mg_dl"] == pytest.approx(50.0)

    exp = compute_nonnegative_postprocessing_experiment(y_true, y_pred_raw)
    assert exp["n_clamped_values"] == 1
    # Raw 30m MAE = (105 + 10)/2 = 57.5, clipped 30m MAE = (100 + 10)/2 = 55.0
    assert exp["raw_overall"]["30m"]["mae"] == pytest.approx(57.5)
    assert exp["nonnegative_overall"]["30m"]["mae"] == pytest.approx(55.0)


def test_patient_cluster_bootstrap_ci_reproducible() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.normal(130.0, 20.0, size=(40, 2)).astype(np.float32)
    p_a = y_true + rng.normal(0.0, 10.0, size=(40, 2)).astype(np.float32)
    p_b = y_true + rng.normal(0.0, 6.0, size=(40, 2)).astype(np.float32)
    pids = np.repeat([f"P{i}" for i in range(8)], 5)

    ci1 = patient_cluster_bootstrap_ci(
        y_true,
        {"Zero-Shot": p_a, "LoRA": p_b},
        pids,
        n_resamples=200,
        seed=42,
        baseline_key="Zero-Shot",
        candidate_key="LoRA",
    )
    ci2 = patient_cluster_bootstrap_ci(
        y_true,
        {"Zero-Shot": p_a, "LoRA": p_b},
        pids,
        n_resamples=200,
        seed=42,
        baseline_key="Zero-Shot",
        candidate_key="LoRA",
    )
    assert ci1["n_patients"] == 8
    assert ci1["paired_delta"]["30m"]["delta_mae_mean"] < 0.0
    assert ci1["paired_delta"]["30m"]["delta_mae_ci95"] == ci2["paired_delta"]["30m"]["delta_mae_ci95"]
