"""Regression tests for hardened Phase 4B --reuse-predictions safeguards."""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import scripts.evaluate_phase4b as eval_p4b


def _make_synthetic_workspace(tmp_path: Path, n_test: int = 60, n_val: int = 55) -> dict[str, Path]:
    """Build a minimal, schema-valid Phase 4B workspace under tmp_path (zero model inference)."""
    processed_dir = tmp_path / "data" / "processed" / "model_a_full"
    p4a_dir = tmp_path / "data" / "processed" / "phase_4a"
    p4b_pred_dir = tmp_path / "data" / "processed" / "phase_4b" / "predictions"
    vis_dir = tmp_path / "reports" / "phase_4b" / "visualizations"
    adapter_dir = tmp_path / "models" / "phase_4b" / "chronos2_lora"
    cfg_dir = tmp_path / "configs"

    for d in (processed_dir, p4a_dir, p4b_pred_dir, vis_dir, adapter_dir, cfg_dir):
        d.mkdir(parents=True, exist_ok=True)

    weight_file = adapter_dir / "adapter_model.safetensors"
    weight_file.write_bytes(b"synthetic-lora-adapter-weights-v1")
    adapter_sha256 = hashlib.sha256(weight_file.read_bytes()).hexdigest()

    rng = np.random.default_rng(42)

    def _make_split_rows(split_name: str, n: int, patient_id: str, session_id: str, cohort: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        x = rng.uniform(80.0, 180.0, size=(n, 16, 1)).astype(np.float32)
        y = np.stack([x[:, -1, 0] + 2.0, x[:, -1, 0] + 4.0], axis=1).astype(np.float32)
        base_ts = pd.Timestamp("2025-01-01 00:00:00")
        anc_ts = [base_ts + pd.Timedelta(minutes=15 * i) for i in range(n)]
        meta = pd.DataFrame(
            {
                "split": split_name,
                "cohort": cohort,
                "pseudo_patient_id": patient_id,
                "pseudo_session_id": session_id,
                "anchor_timestamp": [ts.isoformat() for ts in anc_ts],
                "target_30m_timestamp": [(ts + pd.Timedelta(minutes=30)).isoformat() for ts in anc_ts],
                "target_60m_timestamp": [(ts + pd.Timedelta(minutes=60)).isoformat() for ts in anc_ts],
                "target_30m_mg_dl": y[:, 0],
                "target_60m_mg_dl": y[:, 1],
            }
        )
        return x, y, meta

    half = n_test // 2
    x_t1, y_t1, meta_t1 = _make_split_rows("test", half, "T1_901", "T1_901_s0", "T1DM")
    x_t2, y_t2, meta_t2 = _make_split_rows("test", n_test - half, "T2_902", "T2_902_s0", "T2DM")
    x_test = np.concatenate([x_t1, x_t2], axis=0)
    y_test = np.concatenate([y_t1, y_t2], axis=0)
    meta_test = pd.concat([meta_t1, meta_t2], ignore_index=True)
    np.savez_compressed(processed_dir / "test.npz", X=x_test, y=y_test)

    x_v1, y_v1, meta_v1 = _make_split_rows("val", n_val // 2, "T1_801", "T1_801_s0", "T1DM")
    x_v2, y_v2, meta_v2 = _make_split_rows("val", n_val - (n_val // 2), "T2_802", "T2_802_s0", "T2DM")
    x_val = np.concatenate([x_v1, x_v2], axis=0)
    y_val = np.concatenate([y_v1, y_v2], axis=0)
    meta_val = pd.concat([meta_v1, meta_v2], ignore_index=True)
    np.savez_compressed(processed_dir / "val.npz", X=x_val, y=y_val)
    pd.concat([meta_val, meta_test], ignore_index=True).to_csv(processed_dir / "metadata.csv", index=False)

    # Phase 4A baselines (Persistence & Zero-Shot)
    y_pred_p = np.repeat(x_test[:, -1:, 0], 2, axis=1).astype(np.float32)
    y_pred_z = (y_test - 1.5).astype(np.float32)
    np.savez_compressed(p4a_dir / "persistence_test_predictions.npz", y_pred=y_pred_p, y_true=y_test)
    np.savez_compressed(p4a_dir / "chronos2_test_predictions.npz", y_pred=y_pred_z, y_true=y_test)

    # Phase 4B LoRA predictions (including optional y_pred_full_steps & quantiles)
    y_pred_l = (y_test - 0.5).astype(np.float32)
    y_full = np.zeros((n_test, 4), dtype=np.float32)
    y_full[:, 1] = y_pred_l[:, 0]
    y_full[:, 3] = y_pred_l[:, 1]
    q_low = (y_pred_l - 8.0).astype(np.float32)
    q_high = (y_pred_l + 8.0).astype(np.float32)
    lora_npz = p4b_pred_dir / "chronos2_lora_test_predictions.npz"
    np.savez_compressed(
        lora_npz,
        y_pred=y_pred_l,
        y_pred_full_steps=y_full,
        y_true=y_test,
        q_low=q_low,
        q_high=q_high,
    )

    test_split = eval_p4b.load_model_a_processed_split(processed_dir, split="test", expected_steps=16)
    val_split = eval_p4b.load_model_a_processed_split(processed_dir, split="val", expected_steps=16)

    cfg = {
        "model": {
            "model_id": "amazon/chronos-2",
            "finetune_mode": "lora",
            "context_length": 16,
            "prediction_length": 4,
            "horizon_step_indices": [1, 3],
            "point_quantile": 0.5,
            "quantile_levels": [0.1, 0.5, 0.9],
            "cross_learning": False,
        },
        "data": {
            "model_a_processed_dir": "data/processed/model_a_full",
            "phase4a_predictions_dir": "data/processed/phase_4a",
            "nominal_interval_minutes": 15.0,
            "min_patient_samples": 10,
        },
        "evaluation": {
            "bootstrap_resamples": 20,
            "bootstrap_seed": 42,
        },
        "outputs": {
            "adapter_dir": "models/phase_4b/chronos2_lora",
            "predictions_dir": "data/processed/phase_4b/predictions",
            "visualizations_dir": "reports/phase_4b/visualizations",
        },
    }
    cfg_path = cfg_dir / "chronos2_lora.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    mcfg_prov = eval_p4b._build_model_config_provenance(cfg["model"])
    summary = {
        "split": "test",
        "adapter_dir": str(adapter_dir),
        "adapter_sha256": adapter_sha256,
        "anchor_hash": eval_p4b._compute_anchor_hash(test_split.metadata),
        "model_config": mcfg_prov,
        "test_integrity": test_split.integrity,
        "elapsed_seconds_lora_inference": 12.34,
        "validation_metrics": {"overall": {"30m": {"mae": 10.0}, "60m": {"mae": 15.0}}},
        "validation_provenance": {
            "adapter_dir": str(adapter_dir),
            "adapter_sha256": adapter_sha256,
            "val_integrity": val_split.integrity,
            "anchor_hash": eval_p4b._compute_anchor_hash(val_split.metadata),
            "model_config": mcfg_prov,
        },
    }
    summary_path = p4b_pred_dir / "phase4b_evaluation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "root": tmp_path,
        "config": cfg_path,
        "adapter_dir": adapter_dir,
        "lora_npz": lora_npz,
        "summary_json": summary_path,
        "vis_dir": vis_dir,
    }


def _make_args(ws: dict[str, Path], reuse_predictions: bool = True) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        config=str(ws["config"]),
        adapter_dir=None,
        training_json=None,
        local_files_only=True,
        chunk_size=128,
        eval_validation=False,
        reuse_predictions=reuse_predictions,
    )


def _block_model_inference(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls: list[int] = []

    class _ForbidModel:
        def __init__(self, *args, **kwargs):
            calls.append(1)
            raise AssertionError("Chronos2ZeroShotForecaster must NOT be called during --reuse-predictions")

    monkeypatch.setattr(eval_p4b, "Chronos2ZeroShotForecaster", _ForbidModel)
    return calls


def test_reuse_predictions_missing_npz_raises_without_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    calls = _block_model_inference(monkeypatch)
    ws["lora_npz"].unlink()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])
    assert calls == []


def test_reuse_predictions_missing_required_keys_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    _block_model_inference(monkeypatch)
    with np.load(ws["lora_npz"]) as d:
        y_pred = d["y_pred"]
    np.savez_compressed(ws["lora_npz"], y_pred=y_pred)

    with pytest.raises(ValueError, match="missing required keys"):
        eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])


def test_reuse_predictions_bad_shape_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    _block_model_inference(monkeypatch)
    with np.load(ws["lora_npz"]) as d:
        y_true = d["y_true"]
        y_pred_bad = d["y_pred"][:-1]
    np.savez_compressed(ws["lora_npz"], y_pred=y_pred_bad, y_true=y_true)

    with pytest.raises(ValueError, match="does not match"):
        eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])


def test_reuse_predictions_bad_full_steps_shape_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    _block_model_inference(monkeypatch)
    with np.load(ws["lora_npz"]) as d:
        y_pred = d["y_pred"]
        y_true = d["y_true"]
    np.savez_compressed(
        ws["lora_npz"],
        y_pred=y_pred,
        y_true=y_true,
        y_pred_full_steps=np.zeros((len(y_pred), 2), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="y_pred_full_steps"):
        eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])


def test_reuse_predictions_mismatched_y_true_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    _block_model_inference(monkeypatch)
    with np.load(ws["lora_npz"]) as d:
        y_pred = d["y_pred"]
        y_true_mod = d["y_true"].copy()
    y_true_mod[0, 0] += np.float32(0.01)
    np.savez_compressed(ws["lora_npz"], y_pred=y_pred, y_true=y_true_mod)

    with pytest.raises(ValueError, match="not identical"):
        eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])


def test_reuse_predictions_provenance_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Missing summary JSON
    ws1 = _make_synthetic_workspace(tmp_path / "case1")
    _block_model_inference(monkeypatch)
    ws1["summary_json"].unlink()
    with pytest.raises(ValueError, match="missing summary JSON"):
        eval_p4b.run_evaluation(_make_args(ws1, reuse_predictions=True), project_root=ws1["root"])

    # 2. Adapter directory mismatch
    ws2 = _make_synthetic_workspace(tmp_path / "case2")
    s2 = json.loads(ws2["summary_json"].read_text(encoding="utf-8"))
    s2["adapter_dir"] = str(ws2["root"] / "models" / "other_adapter")
    ws2["summary_json"].write_text(json.dumps(s2), encoding="utf-8")
    with pytest.raises(ValueError, match="Adapter directory provenance mismatch"):
        eval_p4b.run_evaluation(_make_args(ws2, reuse_predictions=True), project_root=ws2["root"])

    # 3. Adapter checkpoint SHA-256 mismatch
    ws3 = _make_synthetic_workspace(tmp_path / "case3")
    (ws3["adapter_dir"] / "adapter_model.safetensors").write_bytes(b"modified-weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        eval_p4b.run_evaluation(_make_args(ws3, reuse_predictions=True), project_root=ws3["root"])

    # 4. Integrity mismatch
    ws4 = _make_synthetic_workspace(tmp_path / "case4")
    s4 = json.loads(ws4["summary_json"].read_text(encoding="utf-8"))
    s4["test_integrity"]["n_patients"] = 99
    ws4["summary_json"].write_text(json.dumps(s4), encoding="utf-8")
    with pytest.raises(ValueError, match="test_integrity"):
        eval_p4b.run_evaluation(_make_args(ws4, reuse_predictions=True), project_root=ws4["root"])

    # 5. Missing adapter checkpoint weights fails safely
    ws5 = _make_synthetic_workspace(tmp_path / "case5")
    (ws5["adapter_dir"] / "adapter_model.safetensors").unlink()
    with pytest.raises(ValueError, match="no adapter weights file found"):
        eval_p4b.run_evaluation(_make_args(ws5, reuse_predictions=True), project_root=ws5["root"])


@pytest.mark.parametrize("missing_key", ["split", "adapter_sha256", "anchor_hash", "model_config"])
def test_reuse_predictions_missing_required_provenance_fields_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_key: str
) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    calls = _block_model_inference(monkeypatch)
    summary = json.loads(ws["summary_json"].read_text(encoding="utf-8"))
    summary.pop(missing_key)
    ws["summary_json"].write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match=missing_key):
        eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])
    assert calls == []


def test_reuse_predictions_mismatched_split_anchor_and_model_config_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Split mismatch
    ws1 = _make_synthetic_workspace(tmp_path / "split_mismatch")
    calls = _block_model_inference(monkeypatch)
    s1 = json.loads(ws1["summary_json"].read_text(encoding="utf-8"))
    s1["split"] = "val"
    ws1["summary_json"].write_text(json.dumps(s1), encoding="utf-8")
    with pytest.raises(ValueError, match="Split provenance mismatch"):
        eval_p4b.run_evaluation(_make_args(ws1, reuse_predictions=True), project_root=ws1["root"])

    # 2. Anchor hash mismatch
    ws2 = _make_synthetic_workspace(tmp_path / "anchor_mismatch")
    s2 = json.loads(ws2["summary_json"].read_text(encoding="utf-8"))
    s2["anchor_hash"] = "0" * 64
    ws2["summary_json"].write_text(json.dumps(s2), encoding="utf-8")
    with pytest.raises(ValueError, match="anchor provenance mismatch"):
        eval_p4b.run_evaluation(_make_args(ws2, reuse_predictions=True), project_root=ws2["root"])

    # 3. Model config mismatch
    ws3 = _make_synthetic_workspace(tmp_path / "cfg_mismatch")
    s3 = json.loads(ws3["summary_json"].read_text(encoding="utf-8"))
    s3["model_config"]["prediction_length"] = 8
    ws3["summary_json"].write_text(json.dumps(s3), encoding="utf-8")
    with pytest.raises(ValueError, match="Model configuration provenance mismatch"):
        eval_p4b.run_evaluation(_make_args(ws3, reuse_predictions=True), project_root=ws3["root"])
    assert calls == []


def test_reuse_predictions_baseline_npz_requirements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Missing baseline y_true fails safely
    ws1 = _make_synthetic_workspace(tmp_path / "base_missing_ytrue")
    calls = _block_model_inference(monkeypatch)
    p_npz1 = ws1["root"] / "data" / "processed" / "phase_4a" / "persistence_test_predictions.npz"
    with np.load(p_npz1) as d:
        np.savez_compressed(p_npz1, y_pred=d["y_pred"])
    with pytest.raises(ValueError, match="missing required keys"):
        eval_p4b.run_evaluation(_make_args(ws1, reuse_predictions=True), project_root=ws1["root"])

    # 2. Mismatched baseline y_true fails safely
    ws2 = _make_synthetic_workspace(tmp_path / "base_bad_ytrue")
    z_npz2 = ws2["root"] / "data" / "processed" / "phase_4a" / "chronos2_test_predictions.npz"
    with np.load(z_npz2) as d:
        y_true_bad = d["y_true"].copy()
        y_true_bad[0, 0] += np.float32(1.0)
        np.savez_compressed(z_npz2, y_pred=d["y_pred"], y_true=y_true_bad)
    with pytest.raises(ValueError, match="y_true does not match"):
        eval_p4b.run_evaluation(_make_args(ws2, reuse_predictions=True), project_root=ws2["root"])

    # 3. Missing zero-shot baseline NPZ under --reuse-predictions raises FileNotFoundError without inference
    ws3 = _make_synthetic_workspace(tmp_path / "base_missing_file")
    z_npz3 = ws3["root"] / "data" / "processed" / "phase_4a" / "chronos2_test_predictions.npz"
    z_npz3.unlink()
    with pytest.raises(FileNotFoundError, match="zero-shot archive is missing"):
        eval_p4b.run_evaluation(_make_args(ws3, reuse_predictions=True), project_root=ws3["root"])
    assert calls == []


def test_reuse_predictions_malformed_quantiles_and_full_steps_value_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Partial quantiles (q_low present, q_high omitted)
    ws1 = _make_synthetic_workspace(tmp_path / "partial_q")
    calls = _block_model_inference(monkeypatch)
    with np.load(ws1["lora_npz"]) as d:
        np.savez_compressed(ws1["lora_npz"], y_pred=d["y_pred"], y_true=d["y_true"], q_low=d["q_low"])
    with pytest.raises(ValueError, match="mismatched quantile arrays"):
        eval_p4b.run_evaluation(_make_args(ws1, reuse_predictions=True), project_root=ws1["root"])

    # 2. Bad quantile shape
    ws2 = _make_synthetic_workspace(tmp_path / "bad_q_shape")
    with np.load(ws2["lora_npz"]) as d:
        np.savez_compressed(
            ws2["lora_npz"],
            y_pred=d["y_pred"],
            y_true=d["y_true"],
            q_low=d["q_low"][:-1],
            q_high=d["q_high"][:-1],
        )
    with pytest.raises(ValueError, match="quantile shapes"):
        eval_p4b.run_evaluation(_make_args(ws2, reuse_predictions=True), project_root=ws2["root"])

    # 3. Non-finite quantile array
    ws3 = _make_synthetic_workspace(tmp_path / "nan_q")
    with np.load(ws3["lora_npz"]) as d:
        q_bad = d["q_high"].copy()
        q_bad[0, 0] = np.nan
        np.savez_compressed(ws3["lora_npz"], y_pred=d["y_pred"], y_true=d["y_true"], q_low=d["q_low"], q_high=q_bad)
    with pytest.raises(ValueError, match="non-finite"):
        eval_p4b.run_evaluation(_make_args(ws3, reuse_predictions=True), project_root=ws3["root"])

    # 4. y_pred_full_steps horizon-slice value mismatch
    ws4 = _make_synthetic_workspace(tmp_path / "full_steps_val_mismatch")
    with np.load(ws4["lora_npz"]) as d:
        y_full_bad = d["y_full" if "y_full" in d.files else "y_pred_full_steps"].copy()
        y_full_bad[0, 1] += np.float32(5.0)
        np.savez_compressed(ws4["lora_npz"], y_pred=d["y_pred"], y_true=d["y_true"], y_pred_full_steps=y_full_bad)
    with pytest.raises(ValueError, match="horizon slice"):
        eval_p4b.run_evaluation(_make_args(ws4, reuse_predictions=True), project_root=ws4["root"])
    assert calls == []


@pytest.mark.parametrize(
    "stale_field,bad_value",
    [
        ("adapter_sha256", "f" * 64),
        ("anchor_hash", "a" * 64),
        ("model_config", {"model_id": "other/model"}),
        ("val_integrity", {"n_samples": 999}),
    ],
)
def test_reuse_predictions_stale_validation_provenance_omits_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale_field: str, bad_value: object
) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    calls = _block_model_inference(monkeypatch)
    summary = json.loads(ws["summary_json"].read_text(encoding="utf-8"))
    summary["validation_provenance"][stale_field] = bad_value
    ws["summary_json"].write_text(json.dumps(summary), encoding="utf-8")

    out_path = eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])
    out = json.loads(out_path.read_text(encoding="utf-8"))
    assert calls == []
    assert out["predictions_reused"] is True
    assert out["validation_metrics"] is None
    assert out["validation_provenance"] is None


def test_reuse_predictions_success_without_quantiles_and_stale_val_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    calls = _block_model_inference(monkeypatch)

    # Strip optional q_low/q_high and drop validation_provenance to ensure validation_metrics is omitted safely
    with np.load(ws["lora_npz"]) as d:
        np.savez_compressed(
            ws["lora_npz"],
            y_pred=d["y_pred"],
            y_pred_full_steps=d["y_pred_full_steps"],
            y_true=d["y_true"],
        )
    raw_npz_sha_before = hashlib.sha256(ws["lora_npz"].read_bytes()).hexdigest()

    summary_before = json.loads(ws["summary_json"].read_text(encoding="utf-8"))
    summary_before.pop("validation_provenance")
    ws["summary_json"].write_text(json.dumps(summary_before), encoding="utf-8")

    out_path = eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])
    out = json.loads(out_path.read_text(encoding="utf-8"))

    assert calls == []
    assert hashlib.sha256(ws["lora_npz"].read_bytes()).hexdigest() == raw_npz_sha_before
    assert out["predictions_reused"] is True
    assert out["elapsed_seconds_lora_inference"] is None
    assert out["historical_elapsed_seconds_lora_inference"] == pytest.approx(12.34)
    assert out["validation_metrics"] is None


def test_reuse_predictions_success_with_quantiles_and_valid_val_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = _make_synthetic_workspace(tmp_path)
    calls = _block_model_inference(monkeypatch)
    raw_npz_sha_before = hashlib.sha256(ws["lora_npz"].read_bytes()).hexdigest()

    out_path = eval_p4b.run_evaluation(_make_args(ws, reuse_predictions=True), project_root=ws["root"])
    out = json.loads(out_path.read_text(encoding="utf-8"))

    assert calls == []
    assert hashlib.sha256(ws["lora_npz"].read_bytes()).hexdigest() == raw_npz_sha_before
    assert out["predictions_reused"] is True
    assert out["elapsed_seconds_lora_inference"] is None
    assert out["historical_elapsed_seconds_lora_inference"] == pytest.approx(12.34)
    assert out["validation_metrics"] is not None
    assert out["validation_metrics"]["overall"]["30m"]["mae"] == pytest.approx(10.0)
    assert (ws["vis_dir"] / "representative_trajectories_3way.png").exists()
