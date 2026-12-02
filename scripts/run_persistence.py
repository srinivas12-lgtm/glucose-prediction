"""Run the Persistence baseline on the Phase 3 Model A test split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.data_loader import load_model_a_processed_split
from src.evaluation.metrics import evaluate_predictions
from src.models.persistence import PersistenceBaseline


def main() -> None:
    split = load_model_a_processed_split(
        processed_dir=PROJECT_ROOT / "data/processed/model_a_full",
        split="test",
        expected_steps=16,
    )
    model = PersistenceBaseline(n_horizons=2)
    res = model.predict_timed(split.X)
    metrics = evaluate_predictions(split.y, res.y_pred, metadata=split.metadata, min_patient_samples=50)

    out_pred_dir = PROJECT_ROOT / "data/processed/phase_4a"
    out_pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_pred_dir / "persistence_test_predictions.npz", y_pred=res.y_pred, y_true=split.y)

    summary = {
        "model": "PersistenceBaseline",
        "dataset": split.dataset_name,
        "split": split.split,
        "lookback_steps": split.lookback_steps,
        "lookback_minutes": split.lookback_minutes,
        "elapsed_seconds": res.elapsed_seconds,
        "integrity": split.integrity,
        "metrics": metrics,
    }
    summary_path = out_pred_dir / "persistence_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Persistence complete in {res.elapsed_seconds:.5f}s; 30m MAE={metrics['overall']['30m']['mae']:.3f}, 60m MAE={metrics['overall']['60m']['mae']:.3f}")


if __name__ == "__main__":
    main()
