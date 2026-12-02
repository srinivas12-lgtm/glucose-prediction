"""Full Phase 4A evaluation, context-length sensitivity experiment, and chart generation."""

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

from src.evaluation.data_loader import build_context_length_test_split, load_model_a_processed_split
from src.evaluation.evaluate import (
    build_patient_comparison_rows,
    compare_model_metrics,
    evaluate_both_models_on_split,
)
from src.evaluation.metrics import evaluate_predictions
from src.evaluation.plotting import (
    plot_actual_vs_predicted,
    plot_context_length_comparison,
    plot_error_distributions,
    plot_model_comparison_bars,
    plot_representative_trajectories,
)
from src.models.chronos2_forecaster import Chronos2ZeroShotForecaster
from src.models.persistence import PersistenceBaseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4A Persistence vs Chronos-2 and generate charts")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/chronos2.yaml"))
    parser.add_argument("--skip-context-experiment", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=512)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    out_cfg = cfg["outputs"]

    pred_dir = PROJECT_ROOT / out_cfg["predictions_dir"]
    vis_dir = PROJECT_ROOT / out_cfg["visualizations_dir"]
    pred_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    split16 = load_model_a_processed_split(
        processed_dir=PROJECT_ROOT / data_cfg["processed_dir"],
        split=data_cfg["split"],
        expected_steps=int(data_cfg["primary_lookback_steps"]),
        nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
    )

    p_npz = pred_dir / "persistence_test_predictions.npz"
    c_npz = pred_dir / "chronos2_test_predictions.npz"
    c_json = pred_dir / "chronos2_metrics.json"
    p_json = pred_dir / "persistence_metrics.json"

    if not (p_npz.exists() and p_json.exists() and c_npz.exists() and c_json.exists()):
        raise FileNotFoundError(
            "Run scripts/run_persistence.py and scripts/run_chronos2_zero_shot.py first so primary 16-step predictions exist."
        )

    p_data = np.load(p_npz)
    c_data = np.load(c_npz)
    y_pred_p = p_data["y_pred"]
    y_pred_c = c_data["y_pred"]
    q_low = c_data["q_low"] if c_data["q_low"].ndim == 2 else None
    q_high = c_data["q_high"] if c_data["q_high"].ndim == 2 else None
    p_summary = json.loads(p_json.read_text(encoding="utf-8"))
    c_summary = json.loads(c_json.read_text(encoding="utf-8"))

    p_metrics = p_summary["metrics"]
    c_metrics = c_summary["metrics"]
    comparison = compare_model_metrics(p_metrics, c_metrics, split16.y, y_pred_p, y_pred_c)
    patient_rows = build_patient_comparison_rows(p_metrics, c_metrics)

    # Generate primary visualizations
    plot_actual_vs_predicted(
        split16.y,
        {"Persistence": y_pred_p, "Chronos-2": y_pred_c},
        vis_dir / "actual_vs_predicted.png",
    )
    plot_error_distributions(
        split16.y,
        {"Persistence": y_pred_p, "Chronos-2": y_pred_c},
        vis_dir / "error_distribution.png",
    )
    plot_model_comparison_bars(
        {"Persistence": p_metrics, "Chronos-2": c_metrics},
        vis_dir / "model_comparison_bars.png",
    )
    plot_representative_trajectories(
        split16.X,
        split16.y,
        {"Persistence": y_pred_p, "Chronos-2": y_pred_c},
        split16.metadata,
        vis_dir / "representative_trajectories.png",
        quantiles_low_high=(q_low, q_high) if (q_low is not None and q_high is not None) else None,
    )

    # Secondary context-length experiment (kept strictly separate from primary 16-step benchmark)
    context_results: list[dict] = []
    if not args.skip_context_experiment:
        persistence = PersistenceBaseline(n_horizons=2)
        forecaster = Chronos2ZeroShotForecaster(
            model_id=model_cfg["model_id"],
            device=model_cfg["device"],
            batch_size=int(model_cfg["batch_size"]),
            prediction_length=int(model_cfg["prediction_length"]),
            horizon_step_indices=tuple(int(i) for i in data_cfg["horizon_step_indices"]),
            quantile_levels=tuple(float(q) for q in model_cfg["quantile_levels"]),
            cross_learning=bool(model_cfg["cross_learning"]),
            local_files_only=bool(args.local_files_only),
        )
        for steps in data_cfg["context_length_experiment_steps"]:
            steps_int = int(steps)
            if steps_int == int(data_cfg["primary_lookback_steps"]):
                context_results.append(
                    {
                        "lookback_steps": steps_int,
                        "lookback_minutes": int(steps_int * 15),
                        "n_samples": split16.integrity["n_samples"],
                        "n_patients": split16.integrity["n_patients"],
                        "persistence": {"overall": p_metrics["overall"], "by_cohort": p_metrics["by_cohort"]},
                        "chronos2": {"overall": c_metrics["overall"], "by_cohort": c_metrics["by_cohort"]},
                        "elapsed_seconds_chronos2": c_summary["elapsed_seconds"],
                    }
                )
                continue

            split_l = build_context_length_test_split(
                aligned_csv_path=PROJECT_ROOT / data_cfg["aligned_csv"],
                lookback_steps=steps_int,
                nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
                split=data_cfg["split"],
            )
            print(f"[Context Experiment] Evaluating L={steps_int} ({split_l.lookback_minutes}m), N={len(split_l.y)}...", flush=True)
            eval_l = evaluate_both_models_on_split(
                split_l.X,
                split_l.y,
                split_l.metadata,
                persistence,
                forecaster,
                min_patient_samples=int(cfg["evaluation"]["min_patient_samples"]),
                chunk_size=args.chunk_size,
            )
            context_results.append(
                {
                    "lookback_steps": steps_int,
                    "lookback_minutes": split_l.lookback_minutes,
                    "n_samples": split_l.integrity["n_samples"],
                    "n_patients": split_l.integrity["n_patients"],
                    "persistence": {
                        "overall": eval_l["persistence_metrics"]["overall"],
                        "by_cohort": eval_l["persistence_metrics"]["by_cohort"],
                    },
                    "chronos2": {
                        "overall": eval_l["chronos_metrics"]["overall"],
                        "by_cohort": eval_l["chronos_metrics"]["by_cohort"],
                    },
                    "elapsed_seconds_chronos2": eval_l["chronos_result"].elapsed_seconds,
                }
            )
        plot_context_length_comparison(context_results, vis_dir / "context_length_comparison.png")

    full_eval = {
        "comparison": comparison,
        "patient_comparison": patient_rows,
        "context_length_experiment": context_results,
    }
    (pred_dir / "phase4a_comparison.json").write_text(json.dumps(full_eval, indent=2), encoding="utf-8")
    print("Phase 4A comparison & charts saved.")


if __name__ == "__main__":
    main()
