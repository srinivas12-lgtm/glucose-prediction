"""Integration test for Phase 4A Persistence vs Chronos-2 evaluation and plotting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.data_loader import load_model_a_processed_split
from src.evaluation.evaluate import evaluate_both_models_on_split
from src.evaluation.plotting import (
    plot_actual_vs_predicted,
    plot_error_distributions,
    plot_model_comparison_bars,
    plot_representative_trajectories,
)
from src.models.chronos2_forecaster import Chronos2ZeroShotForecaster
from src.models.persistence import PersistenceBaseline
from tests.unit.test_phase4a_models_and_metrics import _MockChronos2Pipeline


def test_phase4a_end_to_end_evaluation_and_charts(tmp_path) -> None:
    rng = np.random.default_rng(7)
    n = 12
    X = rng.normal(135.0, 15.0, size=(n, 16, 1)).astype(np.float32)
    y = np.column_stack([X[:, -1, 0] + 3.0, X[:, -1, 0] + 6.0]).astype(np.float32)
    np.savez(tmp_path / "test.npz", X=X, y=y)

    rows = []
    for i in range(n):
        cohort = "T1DM" if i < 6 else "T2DM"
        pid = "T1_0001" if i < 6 else "T2_0002"
        rows.append(
            {
                "cohort": cohort,
                "pseudo_patient_id": pid,
                "pseudo_session_id": f"{pid}_S1",
                "split": "test",
                "anchor_timestamp": f"2021-01-01T{i:02d}:00:00",
                "target_30m_timestamp": f"2021-01-01T{i:02d}:30:00",
                "target_60m_timestamp": f"2021-01-01T{(i+1):02d}:00:00",
                "target_30m_mg_dl": float(y[i, 0]),
                "target_60m_mg_dl": float(y[i, 1]),
            }
        )
    pd.DataFrame(rows).to_csv(tmp_path / "metadata.csv", index=False)

    split = load_model_a_processed_split(processed_dir=tmp_path, split="test", expected_steps=16)
    persistence = PersistenceBaseline(n_horizons=2)
    chronos = Chronos2ZeroShotForecaster(pipeline=_MockChronos2Pipeline(), batch_size=4)

    out = evaluate_both_models_on_split(
        split.X,
        split.y,
        split.metadata,
        persistence,
        chronos,
        min_patient_samples=2,
        chunk_size=6,
    )
    assert out["comparison"]["overall"]["30m"]["chronos2_mae"] < out["comparison"]["overall"]["30m"]["persistence_mae"]

    vis_dir = tmp_path / "vis"
    p1 = plot_actual_vs_predicted(split.y, {"Persistence": out["persistence_result"].y_pred, "Chronos-2": out["chronos_result"].y_pred}, vis_dir / "avp.png")
    p2 = plot_error_distributions(split.y, {"Persistence": out["persistence_result"].y_pred, "Chronos-2": out["chronos_result"].y_pred}, vis_dir / "err.png")
    p3 = plot_model_comparison_bars({"Persistence": out["persistence_metrics"], "Chronos-2": out["chronos_metrics"]}, vis_dir / "bars.png")
    p4 = plot_representative_trajectories(
        split.X,
        split.y,
        {"Persistence": out["persistence_result"].y_pred, "Chronos-2": out["chronos_result"].y_pred},
        split.metadata,
        vis_dir / "traj.png",
        quantiles_low_high=(out["chronos_result"].q_low, out["chronos_result"].q_high),
    )
    for img in (p1, p2, p3, p4):
        assert img.exists() and img.stat().st_size > 1000
