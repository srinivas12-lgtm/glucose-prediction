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
    # Exact float32(39.6) must NOT be miscounted as strictly below sensor floor
    y_pred_raw = np.array([[-5.0, 39.6], [39.59, 50.0]], dtype=np.float32)

    stats = compute_prediction_constraint_stats(y_pred_raw, sensor_floor_mg_dl=39.6)
    assert stats["n_negative"] == 1
    assert stats["n_below_sensor_floor"] == 2  # -5.0 and 39.59 (not exact 39.6)
    assert stats["pred_min_mg_dl"] == pytest.approx(-5.0)
    assert stats["pred_max_mg_dl"] == pytest.approx(50.0)

    exp = compute_nonnegative_postprocessing_experiment(y_true, y_pred_raw)
    assert exp["n_clamped_values"] == 1
    # Raw 30m MAE = (105 + 10.41)/2 = 57.705, clipped 30m MAE = (100 + 10.41)/2 = 55.205
    assert exp["raw_overall"]["30m"]["mae"] == pytest.approx(57.705, abs=1e-4)
    assert exp["nonnegative_overall"]["30m"]["mae"] == pytest.approx(55.205, abs=1e-4)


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



def test_colab_notebook_syntax_pins_and_eval_batch_consistency() -> None:
    import ast
    import json
    from pathlib import Path

    nb_path = Path("notebooks/phase_4b_chronos2_lora_colab.ipynb")
    raw = nb_path.read_text(encoding="utf-8")
    assert "\\u0007" not in raw and "\x07" not in raw

    nb = json.loads(raw)
    all_code = []
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code":
            py_src = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("!"))
            ast.parse(py_src)
            all_code.append(src)

    joined = "\n".join(all_code)
    # Quoted pip constraints & no blind torch reinstall
    assert '"chronos-forecasting==2.3.2"' in joined
    assert '"peft==0.22.0"' in joined
    assert "--upgrade-strategy only-if-needed" in joined
    # Eval batch size matches training batch size 8 cleanly
    assert "BATCH_SIZE = 8" in joined
    assert "per_device_eval_batch_size=BATCH_SIZE" in joined
    assert "DatasetMode.VALIDATION" in joined
    # GPU guard and Drive/upload support present
    assert "torch.cuda.is_available()" in joined
    assert "google.colab" in joined

    with open("configs/chronos2_lora.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["training"]["batch_size"] == cfg["training"]["eval_batch_size"] == 8



def _extract_notebook_manifest_validators():
    """Extract `verify_required_bundle_files` and `validate_segment_manifest` defs from notebook AST."""
    import ast
    import json
    from pathlib import Path
    import pandas as pd

    nb = json.loads(Path("notebooks/phase_4b_chronos2_lora_colab.ipynb").read_text(encoding="utf-8"))
    ns: dict = {"Path": Path, "pd": pd}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        py_src = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("!"))
        tree = ast.parse(py_src)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "REQUIRED_BUNDLE_FILES":
                        exec(compile(ast.Module(body=[node], type_ignores=[]), "<nb>", "exec"), ns)
            elif isinstance(node, ast.FunctionDef) and node.name in {
                "verify_required_bundle_files",
                "validate_segment_manifest",
            }:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "<nb>", "exec"), ns)
    return ns


def test_notebook_requires_segment_manifest_and_validates_strictly(tmp_path) -> None:
    import json
    from pathlib import Path
    import pandas as pd

    nb_path = Path("notebooks/phase_4b_chronos2_lora_colab.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    full_text = "\n".join("".join(c["source"]) for c in nb["cells"])

    # Mandatory wording in both Drive and manual upload docs; never marked optional
    assert "segment_manifest.csv" in full_text
    assert "optional, used for cross-split disjointness audit" not in full_text

    ns = _extract_notebook_manifest_validators()
    assert "segment_manifest.csv" in ns["REQUIRED_BUNDLE_FILES"]
    verify_files = ns["verify_required_bundle_files"]
    validate_manifest = ns["validate_segment_manifest"]

    # 1. Missing manifest must fail loudly
    (tmp_path / "train_series.npz").write_bytes(b"")
    (tmp_path / "val_windows.npz").write_bytes(b"")
    (tmp_path / "val_metadata.csv").write_text("split,pseudo_patient_id\nval,P2\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="segment_manifest.csv"):
        verify_files(tmp_path)
    with pytest.raises(FileNotFoundError, match="segment_manifest.csv"):
        validate_manifest(tmp_path / "segment_manifest.csv")

    # 2. Missing val split or required column must fail
    pd.DataFrame({"split": ["train"], "pseudo_patient_id": ["P1"]}).to_csv(
        tmp_path / "segment_manifest.csv", index=False
    )
    with pytest.raises(ValueError, match="both 'train' and 'val'"):
        validate_manifest(tmp_path / "segment_manifest.csv")

    pd.DataFrame({"split": ["train", "val"], "cohort": ["T1DM", "T2DM"]}).to_csv(
        tmp_path / "segment_manifest.csv", index=False
    )
    with pytest.raises(ValueError, match="missing required column"):
        validate_manifest(tmp_path / "segment_manifest.csv")

    # 3. Overlapping train/val patient must fail
    pd.DataFrame(
        {
            "split": ["train", "train", "val"],
            "cohort": ["T1DM", "T2DM", "T2DM"],
            "pseudo_patient_id": ["T1_shared", "T2_only_tr", "T1_shared"],
        }
    ).to_csv(tmp_path / "segment_manifest.csv", index=False)
    with pytest.raises(ValueError, match="overlap"):
        validate_manifest(tmp_path / "segment_manifest.csv")

    # 4. Valid disjoint manifest passes both file and disjointness checks
    pd.DataFrame(
        {
            "split": ["train", "train", "val"],
            "cohort": ["T1DM", "T2DM", "T2DM"],
            "pseudo_patient_id": ["T1_tr1", "T2_tr2", "T2_val1"],
        }
    ).to_csv(tmp_path / "segment_manifest.csv", index=False)
    assert "segment_manifest.csv" in verify_files(tmp_path)
    summary = validate_manifest(tmp_path / "segment_manifest.csv")
    assert summary["n_train_patients"] == 2
    assert summary["n_val_patients"] == 1
    assert summary["patient_overlap"] == 0
