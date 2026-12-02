"""Evaluate Persistence vs Chronos-2 Zero-Shot vs Chronos-2 LoRA Fine-Tuned."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.data_loader import load_model_a_processed_split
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4B Chronos-2 LoRA against Phase 4A baselines")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/chronos2_lora.yaml"))
    parser.add_argument("--adapter-dir", default=None, help="Override path to saved LoRA adapter directory")
    parser.add_argument("--training-json", default=None, help="Optional path to training_run.json")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--eval-validation", action="store_true", help="Also compute validation 30m/60m MAE & RMSE")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    out_cfg = cfg["outputs"]
    eval_cfg = cfg["evaluation"]

    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else (PROJECT_ROOT / out_cfg["adapter_dir"])
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Missing LoRA adapter directory: {adapter_dir}")

    # Load identical locked Phase 4A test split
    test_split = load_model_a_processed_split(
        processed_dir=PROJECT_ROOT / data_cfg["model_a_processed_dir"],
        split="test",
        expected_steps=int(model_cfg["context_length"]),
        nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
    )

    p4a_dir = PROJECT_ROOT / data_cfg["phase4a_predictions_dir"]
    p_npz = p4a_dir / "persistence_test_predictions.npz"
    z_npz = p4a_dir / "chronos2_test_predictions.npz"
    if p_npz.exists():
        y_pred_p = np.load(p_npz)["y_pred"].astype(np.float32)
    else:
        y_pred_p = PersistenceBaseline(n_horizons=2).predict(test_split.X)

    if z_npz.exists():
        y_pred_z = np.load(z_npz)["y_pred"].astype(np.float32)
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

    val_metrics_summary: dict | None = None
    if args.eval_validation:
        val_split = load_model_a_processed_split(
            processed_dir=PROJECT_ROOT / data_cfg["model_a_processed_dir"],
            split="val",
            expected_steps=int(model_cfg["context_length"]),
            nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
        )
        val_pred = lora_forecaster.predict(val_split.X, chunk_size=args.chunk_size).y_pred
        val_metrics_summary = evaluate_predictions(
            val_split.y, val_pred, metadata=val_split.metadata, min_patient_samples=min_pts
        )

    pred_out_dir = PROJECT_ROOT / out_cfg["predictions_dir"]
    pred_out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pred_out_dir / "chronos2_lora_test_predictions.npz",
        y_pred=y_pred_l,
        y_pred_full_steps=lora_res.y_pred_full_steps,
        y_true=test_split.y,
        q_low=lora_res.q_low if lora_res.q_low is not None else np.empty(0),
        q_high=lora_res.q_high if lora_res.q_high is not None else np.empty(0),
    )

    vis_dir = PROJECT_ROOT / out_cfg["visualizations_dir"]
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
        quantiles_low_high=(
            (lora_res.q_low, lora_res.q_high)
            if (lora_res.q_low is not None and lora_res.q_high is not None)
            else None
        ),
    )
    plot_per_patient_mae_comparison(metrics_map, vis_dir / "per_patient_comparison_3way.png")

    train_json_path = Path(args.training_json) if args.training_json else (adapter_dir.parent / "training_run.json")
    if train_json_path.exists():
        train_meta = json.loads(train_json_path.read_text(encoding="utf-8"))
        plot_training_loss_curves(train_meta.get("training_history", []), vis_dir / "training_validation_loss.png")

    out_summary = {
        "adapter_dir": str(adapter_dir),
        "test_integrity": test_split.integrity,
        "elapsed_seconds_lora_inference": lora_res.elapsed_seconds,
        "metrics": metrics_map,
        "bootstrap_ci": bootstrap,
        "prediction_constraints": constraints,
        "nonnegative_postprocessing_experiment": postproc_nonneg,
        "validation_metrics": val_metrics_summary,
    }
    (pred_out_dir / "phase4b_evaluation_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(
        f"Phase 4B evaluation complete: LoRA 30m MAE={m_l['overall']['30m']['mae']:.3f}, "
        f"60m MAE={m_l['overall']['60m']['mae']:.3f}"
    )


if __name__ == "__main__":
    main()
