"""Run Chronos-2 zero-shot inference on the Phase 3 Model A test split."""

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
from src.models.chronos2_forecaster import Chronos2ZeroShotForecaster


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chronos-2 zero-shot forecasting on Model A test split")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/chronos2.yaml"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    out_cfg = cfg["outputs"]

    split = load_model_a_processed_split(
        processed_dir=PROJECT_ROOT / data_cfg["processed_dir"],
        split=data_cfg["split"],
        expected_steps=int(data_cfg["primary_lookback_steps"]),
        nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
    )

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

    def _on_progress(done: int, total: int, elapsed_s: float) -> None:
        rate = done / elapsed_s if elapsed_s > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        print(f"[Chronos-2] {done}/{total} ({100.0*done/total:.1f}%) elapsed={elapsed_s:.1f}s eta={eta:.1f}s", flush=True)

    res = forecaster.predict(split.X, chunk_size=args.chunk_size, progress_callback=_on_progress)
    metrics = evaluate_predictions(
        split.y,
        res.y_pred,
        metadata=split.metadata,
        min_patient_samples=int(cfg["evaluation"]["min_patient_samples"]),
    )

    out_pred_dir = PROJECT_ROOT / out_cfg["predictions_dir"]
    out_pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_pred_dir / "chronos2_test_predictions.npz",
        y_pred=res.y_pred,
        y_pred_full_steps=res.y_pred_full_steps,
        y_true=split.y,
        q_low=res.q_low if res.q_low is not None else np.empty(0),
        q_high=res.q_high if res.q_high is not None else np.empty(0),
    )

    summary = {
        "model": model_cfg["model_id"],
        "mode": "zero_shot",
        "device": res.device,
        "batch_size": forecaster.batch_size,
        "prediction_length": forecaster.prediction_length,
        "horizon_step_indices": list(forecaster.horizon_step_indices),
        "quantile_levels": forecaster.quantile_levels,
        "cross_learning": forecaster.cross_learning,
        "input_shape": list(res.input_shape),
        "raw_output_step_shape": list(res.raw_output_step_shape),
        "elapsed_seconds": res.elapsed_seconds,
        "samples_per_second": res.samples_per_second,
        "dataset": split.dataset_name,
        "split": split.split,
        "lookback_steps": split.lookback_steps,
        "lookback_minutes": split.lookback_minutes,
        "integrity": split.integrity,
        "metrics": metrics,
    }
    (out_pred_dir / "chronos2_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Chronos-2 zero-shot complete in {res.elapsed_seconds:.2f}s ({res.samples_per_second:.1f} seq/s); "
        f"30m MAE={metrics['overall']['30m']['mae']:.3f}, 60m MAE={metrics['overall']['60m']['mae']:.3f}"
    )


if __name__ == "__main__":
    main()
