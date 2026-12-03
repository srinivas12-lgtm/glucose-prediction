"""Evaluate Persistence vs Chronos-2 Zero-Shot vs Chronos-2 LoRA Fine-Tuned."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.data_loader import LoadedSplit, load_model_a_processed_split
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.phase4b_evaluator import (
    compute_nonnegative_postprocessing_experiment,
    compute_prediction_constraint_stats,
    patient_cluster_bootstrap_ci,
    plot_per_patient_mae_comparison,
    plot_three_way_metric_comparison,
    plot_training_loss_curves,
)
from src.evaluation.plotting import (
    plot_actual_vs_predicted,
    plot_error_distributions,
    plot_representative_trajectories,
)
from src.models.chronos2_forecaster import Chronos2ZeroShotForecaster
from src.models.persistence import PersistenceBaseline


def _compute_adapter_sha256(adapter_dir: Path, required: bool = False) -> str | None:
    """Compute SHA-256 of the primary adapter weight file when present."""
    for candidate in ("adapter_model.safetensors", "adapter_model.bin", "model.safetensors"):
        weight_path = adapter_dir / candidate
        if weight_path.exists() and weight_path.is_file():
            digest = hashlib.sha256()
            with weight_path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
    if required:
        raise ValueError(
            f"Cannot verify adapter checkpoint provenance: no adapter weights file found in {adapter_dir}"
        )
    return None


def _compute_anchor_hash(metadata: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint of ordered split anchors."""
    cols = [
        c
        for c in (
            "pseudo_patient_id",
            "pseudo_session_id",
            "anchor_timestamp",
            "target_30m_timestamp",
            "target_60m_timestamp",
        )
        if c in metadata.columns
    ]
    if not cols:
        raise ValueError("Metadata missing anchor identifier columns needed for provenance verification")
    digest = hashlib.sha256()
    digest.update(("|".join(cols) + "\n").encode("utf-8"))
    for row in metadata[cols].itertuples(index=False, name=None):
        digest.update(("|".join(str(v) for v in row) + "\n").encode("utf-8"))
    return digest.hexdigest()


def _build_model_config_provenance(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize model configuration fields recorded for evaluation provenance."""
    return {
        "model_id": str(model_cfg["model_id"]),
        "finetune_mode": str(model_cfg.get("finetune_mode", "lora")),
        "context_length": int(model_cfg["context_length"]),
        "prediction_length": int(model_cfg["prediction_length"]),
        "horizon_step_indices": [int(i) for i in model_cfg["horizon_step_indices"]],
        "point_quantile": float(model_cfg["point_quantile"]),
        "quantile_levels": [float(q) for q in model_cfg["quantile_levels"]],
        "cross_learning": bool(model_cfg["cross_learning"]),
    }


def _validate_integrity_match(stored: Any, expected: dict[str, Any], label: str = "test_integrity") -> None:
    """Verify stored split integrity dictionary matches current split integrity."""
    if not isinstance(stored, dict) or not stored:
        raise ValueError(f"Cannot verify provenance: missing or invalid {label}")
    required_keys = (
        "n_samples",
        "lookback_steps",
        "n_features",
        "n_patients",
        "n_sessions",
        "cohort_counts",
        "patient_split_overlap",
    )
    for key in required_keys:
        if key not in stored:
            raise ValueError(f"Cannot verify provenance: {label} missing required key '{key}'")
        if stored[key] != expected[key]:
            raise ValueError(
                f"Provenance mismatch in {label}['{key}']: stored={stored[key]!r}, expected={expected[key]!r}"
            )
    for key, exp_val in expected.items():
        if key not in stored:
            continue
        got_val = stored[key]
        if isinstance(exp_val, float):
            if not isinstance(got_val, (int, float)) or not math.isclose(
                float(got_val), exp_val, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError(
                    f"Provenance mismatch in {label}['{key}']: stored={got_val!r}, expected={exp_val!r}"
                )
        elif got_val != exp_val:
            raise ValueError(
                f"Provenance mismatch in {label}['{key}']: stored={got_val!r}, expected={exp_val!r}"
            )


def _validate_baseline_npz(npz_path: Path, expected_y: np.ndarray, label: str) -> np.ndarray:
    """Load and validate a baseline prediction NPZ against the current locked test split."""
    with np.load(npz_path) as data:
        missing = sorted({"y_pred", "y_true"} - set(data.files))
        if missing:
            raise ValueError(f"{label} prediction archive {npz_path} missing required keys: {missing}")
        y_pred = data["y_pred"].astype(np.float32)
        y_true = data["y_true"].astype(np.float32)
        if y_pred.shape != expected_y.shape:
            raise ValueError(
                f"{label} prediction shape {y_pred.shape} does not match expected shape {expected_y.shape}"
            )
        if not np.all(np.isfinite(y_pred)) or not np.all(np.isfinite(y_true)):
            raise ValueError(f"{label} prediction archive {npz_path} contains non-finite values")
        if y_true.shape != expected_y.shape or not np.array_equal(y_true, expected_y):
            raise ValueError(f"{label} prediction archive {npz_path} y_true does not match current test_split.y")
    return y_pred


def _is_validation_provenance_valid(
    prev_summary: dict[str, Any],
    val_split: LoadedSplit | None,
    adapter_dir: Path,
    current_adapter_sha256: str | None,
    expected_model_cfg: dict[str, Any],
) -> bool:
    """Return True only when stored validation_metrics have matching val split and checkpoint provenance."""
    if prev_summary.get("validation_metrics") is None or val_split is None:
        return False
    val_prov = prev_summary.get("validation_provenance")
    if not isinstance(val_prov, dict):
        return False
    stored_adapter = val_prov.get("adapter_dir")
    if not stored_adapter or Path(stored_adapter).resolve() != adapter_dir.resolve():
        return False
    stored_sha = val_prov.get("adapter_sha256")
    if not stored_sha or not current_adapter_sha256 or stored_sha != current_adapter_sha256:
        return False
    try:
        _validate_integrity_match(val_prov.get("val_integrity"), val_split.integrity, label="val_integrity")
    except ValueError:
        return False
    stored_anchor_hash = val_prov.get("anchor_hash")
    if not stored_anchor_hash or stored_anchor_hash != _compute_anchor_hash(val_split.metadata):
        return False
    stored_model_cfg = val_prov.get("model_config")
    if not isinstance(stored_model_cfg, dict) or stored_model_cfg != expected_model_cfg:
        return False
    return True


def validate_and_load_reused_predictions(
    pred_npz_path: Path,
    summary_json_path: Path,
    test_split: LoadedSplit,
    adapter_dir: Path,
    model_cfg: dict[str, Any],
    val_split: LoadedSplit | None = None,
) -> dict[str, Any]:
    """Strictly validate reused LoRA predictions and provenance before skipping fresh inference."""
    if not pred_npz_path.exists():
        raise FileNotFoundError(
            f"--reuse-predictions requested, but prediction archive does not exist: {pred_npz_path}"
        )
    if not summary_json_path.exists():
        raise ValueError(
            f"Cannot verify provenance for --reuse-predictions; missing summary JSON: {summary_json_path}"
        )

    prev_summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    if not isinstance(prev_summary, dict):
        raise ValueError(f"Invalid summary JSON structure in {summary_json_path}")

    stored_adapter_dir = prev_summary.get("adapter_dir")
    if not stored_adapter_dir:
        raise ValueError("Cannot verify provenance: missing 'adapter_dir' in prior summary JSON")
    if Path(stored_adapter_dir).resolve() != adapter_dir.resolve():
        raise ValueError(
            f"Adapter directory provenance mismatch: stored={stored_adapter_dir!r}, active={str(adapter_dir)!r}"
        )

    stored_split = prev_summary.get("split")
    if not stored_split:
        raise ValueError("Cannot verify provenance: missing 'split' in prior summary JSON")
    if stored_split != test_split.split:
        raise ValueError(
            f"Split provenance mismatch: stored={stored_split!r}, expected={test_split.split!r}"
        )

    _validate_integrity_match(prev_summary.get("test_integrity"), test_split.integrity, label="test_integrity")

    current_adapter_sha256 = _compute_adapter_sha256(adapter_dir, required=True)
    stored_sha256 = prev_summary.get("adapter_sha256")
    if not stored_sha256:
        raise ValueError("Cannot verify provenance: missing 'adapter_sha256' in prior summary JSON")
    if stored_sha256 != current_adapter_sha256:
        raise ValueError(
            f"Adapter checkpoint SHA-256 mismatch: stored={stored_sha256}, current={current_adapter_sha256}"
        )

    current_anchor_hash = _compute_anchor_hash(test_split.metadata)
    stored_anchor_hash = prev_summary.get("anchor_hash")
    if not stored_anchor_hash:
        raise ValueError("Cannot verify provenance: missing 'anchor_hash' in prior summary JSON")
    if stored_anchor_hash != current_anchor_hash:
        raise ValueError("Test split anchor provenance mismatch between summary JSON and current locked test split")

    expected_mcfg = _build_model_config_provenance(model_cfg)
    stored_mcfg = prev_summary.get("model_config")
    if not isinstance(stored_mcfg, dict) or not stored_mcfg:
        raise ValueError("Cannot verify provenance: missing 'model_config' in prior summary JSON")
    if stored_mcfg != expected_mcfg:
        raise ValueError(f"Model configuration provenance mismatch: stored={stored_mcfg!r}, expected={expected_mcfg!r}")

    with np.load(pred_npz_path) as lz:
        missing_keys = sorted({"y_pred", "y_true"} - set(lz.files))
        if missing_keys:
            raise ValueError(f"Reused prediction NPZ {pred_npz_path} missing required keys: {missing_keys}")

        y_pred_l = lz["y_pred"].astype(np.float32)
        y_true_l = lz["y_true"].astype(np.float32)

        if y_pred_l.shape != test_split.y.shape:
            raise ValueError(
                f"Reused y_pred shape {y_pred_l.shape} does not match current locked test_split.y {test_split.y.shape}"
            )
        if y_true_l.shape != test_split.y.shape:
            raise ValueError(
                f"Reused y_true shape {y_true_l.shape} does not match current locked test_split.y {test_split.y.shape}"
            )
        if not np.all(np.isfinite(y_pred_l)) or not np.all(np.isfinite(y_true_l)):
            raise ValueError(f"Reused prediction NPZ {pred_npz_path} contains non-finite values")
        if not np.array_equal(y_true_l, test_split.y):
            raise ValueError(
                "Reused prediction NPZ 'y_true' is not identical to current locked test_split.y"
            )

        if "y_pred_full_steps" in lz.files:
            y_full = lz["y_pred_full_steps"].astype(np.float32)
            expected_full_shape = (len(test_split.y), int(model_cfg["prediction_length"]))
            if y_full.shape != expected_full_shape or not np.all(np.isfinite(y_full)):
                raise ValueError(
                    f"Reused y_pred_full_steps shape/values invalid: got {y_full.shape}, expected {expected_full_shape}"
                )
            horizon_idx = [int(i) for i in model_cfg["horizon_step_indices"]]
            if not np.allclose(y_full[:, horizon_idx], y_pred_l, atol=1e-6):
                raise ValueError("Reused y_pred_full_steps horizon slice does not match y_pred")

        has_q_low = "q_low" in lz.files and lz["q_low"].size > 0
        has_q_high = "q_high" in lz.files and lz["q_high"].size > 0
        if has_q_low != has_q_high:
            raise ValueError("Reused prediction NPZ has mismatched quantile arrays (one empty/missing)")
        if has_q_low and has_q_high:
            q_low = lz["q_low"].astype(np.float32)
            q_high = lz["q_high"].astype(np.float32)
            if q_low.shape != test_split.y.shape or q_high.shape != test_split.y.shape:
                raise ValueError(
                    f"Reused quantile shapes {(q_low.shape, q_high.shape)} do not match {test_split.y.shape}"
                )
            if not np.all(np.isfinite(q_low)) or not np.all(np.isfinite(q_high)):
                raise ValueError("Reused quantile arrays contain non-finite values")
        else:
            q_low = None
            q_high = None

    reused_val_metrics = (
        prev_summary["validation_metrics"]
        if _is_validation_provenance_valid(
            prev_summary,
            val_split=val_split,
            adapter_dir=adapter_dir,
            current_adapter_sha256=current_adapter_sha256,
            expected_model_cfg=expected_mcfg,
        )
        else None
    )
    historical_elapsed = prev_summary.get("elapsed_seconds_lora_inference")
    if historical_elapsed is None:
        historical_elapsed = prev_summary.get("historical_elapsed_seconds_lora_inference")

    return {
        "y_pred": y_pred_l,
        "q_low": q_low,
        "q_high": q_high,
        "historical_elapsed_seconds_lora_inference": (
            float(historical_elapsed) if historical_elapsed is not None else None
        ),
        "validation_metrics": reused_val_metrics,
        "validation_provenance": prev_summary.get("validation_provenance") if reused_val_metrics is not None else None,
        "adapter_sha256": current_adapter_sha256,
        "anchor_hash": current_anchor_hash,
        "model_config": expected_mcfg,
    }


def _resolve_project_path(raw_path: str | Path, base_dir: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path)


def run_evaluation(args: argparse.Namespace, project_root: Path = PROJECT_ROOT) -> Path:
    """Run Phase 4B evaluation or verified prediction-reuse reporting."""
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    out_cfg = cfg["outputs"]
    eval_cfg = cfg["evaluation"]

    adapter_dir = (
        Path(args.adapter_dir) if args.adapter_dir else _resolve_project_path(out_cfg["adapter_dir"], project_root)
    )
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Missing LoRA adapter directory: {adapter_dir}")

    processed_dir = _resolve_project_path(data_cfg["model_a_processed_dir"], project_root)
    # Load identical locked Phase 4A test split
    test_split = load_model_a_processed_split(
        processed_dir=processed_dir,
        split="test",
        expected_steps=int(model_cfg["context_length"]),
        nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
    )

    p4a_dir = _resolve_project_path(data_cfg["phase4a_predictions_dir"], project_root)
    p_npz = p4a_dir / "persistence_test_predictions.npz"
    z_npz = p4a_dir / "chronos2_test_predictions.npz"

    if p_npz.exists():
        y_pred_p = _validate_baseline_npz(p_npz, test_split.y, "Persistence")
    elif args.reuse_predictions:
        raise FileNotFoundError(f"--reuse-predictions requested, but baseline archive is missing: {p_npz}")
    else:
        y_pred_p = PersistenceBaseline(n_horizons=2).predict(test_split.X)

    if z_npz.exists():
        y_pred_z = _validate_baseline_npz(z_npz, test_split.y, "Chronos-2 Zero-Shot")
    elif args.reuse_predictions:
        raise FileNotFoundError(f"--reuse-predictions requested, but zero-shot archive is missing: {z_npz}")
    else:
        zs = Chronos2ZeroShotForecaster(
            model_id=model_cfg["model_id"],
            device="auto",
            batch_size=128,
            prediction_length=int(model_cfg["prediction_length"]),
            horizon_step_indices=tuple(int(i) for i in model_cfg["horizon_step_indices"]),
            quantile_levels=tuple(float(q) for q in model_cfg["quantile_levels"]),
            cross_learning=bool(model_cfg["cross_learning"]),
            local_files_only=bool(args.local_files_only),
        )
        y_pred_z = zs.predict(test_split.X, chunk_size=args.chunk_size).y_pred

    pred_out_dir = _resolve_project_path(out_cfg["predictions_dir"], project_root)
    pred_npz_path = pred_out_dir / "chronos2_lora_test_predictions.npz"
    summary_json_path = pred_out_dir / "phase4b_evaluation_summary.json"

    val_split: LoadedSplit | None = None
    if args.reuse_predictions or args.eval_validation:
        val_npz_path = processed_dir / "val.npz"
        if val_npz_path.exists():
            val_split = load_model_a_processed_split(
                processed_dir=processed_dir,
                split="val",
                expected_steps=int(model_cfg["context_length"]),
                nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
            )
        elif args.eval_validation:
            raise FileNotFoundError(f"Missing validation split archive: {val_npz_path}")

    lora_forecaster = None
    lora_res = None
    reused_predictions = bool(args.reuse_predictions)
    if reused_predictions:
        reused = validate_and_load_reused_predictions(
            pred_npz_path=pred_npz_path,
            summary_json_path=summary_json_path,
            test_split=test_split,
            adapter_dir=adapter_dir,
            model_cfg=model_cfg,
            val_split=val_split,
        )
        y_pred_l = reused["y_pred"]
        q_low = reused["q_low"]
        q_high = reused["q_high"]
        lora_elapsed_seconds = None
        historical_elapsed_seconds = reused["historical_elapsed_seconds_lora_inference"]
        reused_val_metrics = reused["validation_metrics"]
        val_provenance = reused["validation_provenance"]
        adapter_sha256 = reused["adapter_sha256"]
        anchor_hash = reused["anchor_hash"]
        model_config_prov = reused["model_config"]
    else:
        # Load LoRA fine-tuned adapter checkpoint via Chronos2Pipeline.from_pretrained (merges PEFT weights cleanly)
        lora_forecaster = Chronos2ZeroShotForecaster(
            model_id=str(adapter_dir),
            device="auto",
            batch_size=128,
            prediction_length=int(model_cfg["prediction_length"]),
            horizon_step_indices=tuple(int(i) for i in model_cfg["horizon_step_indices"]),
            quantile_levels=tuple(float(q) for q in model_cfg["quantile_levels"]),
            cross_learning=bool(model_cfg["cross_learning"]),
            local_files_only=bool(args.local_files_only),
        )
        lora_res = lora_forecaster.predict(test_split.X, chunk_size=args.chunk_size)
        y_pred_l = lora_res.y_pred
        q_low = lora_res.q_low
        q_high = lora_res.q_high
        lora_elapsed_seconds = float(lora_res.elapsed_seconds)
        historical_elapsed_seconds = None
        reused_val_metrics = None
        val_provenance = None
        adapter_sha256 = _compute_adapter_sha256(adapter_dir)
        anchor_hash = _compute_anchor_hash(test_split.metadata)
        model_config_prov = _build_model_config_provenance(model_cfg)

    min_pts = int(data_cfg["min_patient_samples"])
    m_p = evaluate_predictions(test_split.y, y_pred_p, metadata=test_split.metadata, min_patient_samples=min_pts)
    m_z = evaluate_predictions(test_split.y, y_pred_z, metadata=test_split.metadata, min_patient_samples=min_pts)
    m_l = evaluate_predictions(test_split.y, y_pred_l, metadata=test_split.metadata, min_patient_samples=min_pts)

    preds_map = {
        "Persistence": y_pred_p,
        "Chronos-2 Zero-Shot": y_pred_z,
        "Chronos-2 LoRA": y_pred_l,
    }
    metrics_map = {
        "Persistence": m_p,
        "Chronos-2 Zero-Shot": m_z,
        "Chronos-2 LoRA": m_l,
    }

    bootstrap = patient_cluster_bootstrap_ci(
        test_split.y,
        preds_map,
        test_split.metadata["pseudo_patient_id"],
        n_resamples=int(eval_cfg["bootstrap_resamples"]),
        seed=int(eval_cfg["bootstrap_seed"]),
    )
    constraints = {name: compute_prediction_constraint_stats(arr) for name, arr in preds_map.items()}
    postproc_nonneg = compute_nonnegative_postprocessing_experiment(
        test_split.y, y_pred_l, metadata=test_split.metadata
    )

    val_metrics_summary: dict | None = reused_val_metrics
    if args.eval_validation:
        assert val_split is not None
        if lora_forecaster is None:
            lora_forecaster = Chronos2ZeroShotForecaster(
                model_id=str(adapter_dir),
                device="auto",
                batch_size=128,
                prediction_length=int(model_cfg["prediction_length"]),
                horizon_step_indices=tuple(int(i) for i in model_cfg["horizon_step_indices"]),
                quantile_levels=tuple(float(q) for q in model_cfg["quantile_levels"]),
                cross_learning=bool(model_cfg["cross_learning"]),
                local_files_only=bool(args.local_files_only),
            )
        val_pred = lora_forecaster.predict(val_split.X, chunk_size=args.chunk_size).y_pred
        val_metrics_summary = evaluate_predictions(
            val_split.y, val_pred, metadata=val_split.metadata, min_patient_samples=min_pts
        )
        val_provenance = {
            "adapter_dir": str(adapter_dir),
            "adapter_sha256": adapter_sha256,
            "val_integrity": val_split.integrity,
            "anchor_hash": _compute_anchor_hash(val_split.metadata),
            "model_config": model_config_prov,
        }

    pred_out_dir.mkdir(parents=True, exist_ok=True)
    if not reused_predictions:
        assert lora_res is not None
        np.savez_compressed(
            pred_npz_path,
            y_pred=y_pred_l,
            y_pred_full_steps=lora_res.y_pred_full_steps,
            y_true=test_split.y,
            q_low=q_low if q_low is not None else np.empty(0),
            q_high=q_high if q_high is not None else np.empty(0),
        )

    vis_dir = _resolve_project_path(out_cfg["visualizations_dir"], project_root)
    vis_dir.mkdir(parents=True, exist_ok=True)
    plot_three_way_metric_comparison(metrics_map, "mae", vis_dir / "mae_comparison_3way.png")
    plot_three_way_metric_comparison(metrics_map, "rmse", vis_dir / "rmse_comparison_3way.png")
    plot_actual_vs_predicted(test_split.y, preds_map, vis_dir / "actual_vs_predicted_3way.png")
    plot_error_distributions(test_split.y, preds_map, vis_dir / "error_distribution_3way.png")
    plot_representative_trajectories(
        test_split.X,
        test_split.y,
        preds_map,
        test_split.metadata,
        vis_dir / "representative_trajectories_3way.png",
        quantiles_low_high=((q_low, q_high) if (q_low is not None and q_high is not None) else None),
    )
    plot_per_patient_mae_comparison(metrics_map, vis_dir / "per_patient_comparison_3way.png")

    train_json_path = Path(args.training_json) if args.training_json else (adapter_dir.parent / "training_run.json")
    if train_json_path.exists():
        train_meta = json.loads(train_json_path.read_text(encoding="utf-8"))
        plot_training_loss_curves(train_meta.get("training_history", []), vis_dir / "training_validation_loss.png")

    out_summary = {
        "split": test_split.split,
        "predictions_reused": reused_predictions,
        "adapter_dir": str(adapter_dir),
        "adapter_sha256": adapter_sha256,
        "anchor_hash": anchor_hash,
        "model_config": model_config_prov,
        "test_integrity": test_split.integrity,
        "elapsed_seconds_lora_inference": lora_elapsed_seconds,
        "historical_elapsed_seconds_lora_inference": historical_elapsed_seconds,
        "metrics": metrics_map,
        "bootstrap_ci": bootstrap,
        "prediction_constraints": constraints,
        "nonnegative_postprocessing_experiment": postproc_nonneg,
        "validation_metrics": val_metrics_summary,
        "validation_provenance": val_provenance,
    }
    summary_json_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(
        f"Phase 4B evaluation complete: LoRA 30m MAE={m_l['overall']['30m']['mae']:.3f}, "
        f"60m MAE={m_l['overall']['60m']['mae']:.3f}"
    )
    return summary_json_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4B Chronos-2 LoRA against Phase 4A baselines")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/chronos2_lora.yaml"))
    parser.add_argument("--adapter-dir", default=None, help="Override path to saved LoRA adapter directory")
    parser.add_argument("--training-json", default=None, help="Optional path to training_run.json")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--eval-validation", action="store_true", help="Also compute validation 30m/60m MAE & RMSE")
    parser.add_argument(
        "--reuse-predictions",
        action="store_true",
        help="Reuse existing saved LoRA test predictions without overwriting raw .npz files",
    )
    args = parser.parse_args(argv)
    run_evaluation(args)


if __name__ == "__main__":
    main()
