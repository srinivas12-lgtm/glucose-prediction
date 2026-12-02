"""Unit tests for Phase 4A Persistence baseline, evaluation metrics, and data loader."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.data_loader import load_model_a_processed_split
from src.evaluation.evaluate import build_patient_comparison_rows, compare_model_metrics
from src.evaluation.metrics import (
    compute_regression_metrics,
    evaluate_horizons,
    evaluate_predictions,
)
from src.models.chronos2_forecaster import Chronos2ZeroShotForecaster
from src.models.persistence import PersistenceBaseline


def test_persistence_baseline_uses_last_cgm_value_only() -> None:
    X = np.array(
        [
            [[100.0], [110.0], [125.5]],
            [[200.0], [180.0], [165.0]],
        ],
        dtype=np.float32,
    )
    model = PersistenceBaseline(n_horizons=2)
    preds = model.predict(X)
    assert preds.shape == (2, 2)
    assert preds.dtype == np.float32
    np.testing.assert_allclose(preds, np.array([[125.5, 125.5], [165.0, 165.0]], dtype=np.float32))


def test_persistence_rejects_multifeature_or_nonfinite_inputs() -> None:
    model = PersistenceBaseline()
    with pytest.raises(ValueError, match="univariate"):
        model.predict(np.ones((2, 16, 3), dtype=np.float32))
    bad = np.ones((2, 16, 1), dtype=np.float32)
    bad[0, 5, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        model.predict(bad)


def test_metrics_known_values_and_bias_sign_convention() -> None:
    y_true = np.array([100.0, 120.0, 140.0, 160.0])
    # Exact +2.0 overprediction everywhere -> MAE=2, RMSE=2, MSE=4, Bias=+2
    y_pred = y_true + 2.0
    m = compute_regression_metrics(y_true, y_pred)
    assert m["n_samples"] == 4
    assert m["mae"] == pytest.approx(2.0)
    assert m["mse"] == pytest.approx(4.0)
    assert m["rmse"] == pytest.approx(2.0)
    assert m["bias"] == pytest.approx(2.0)
    assert m["r2"] == pytest.approx(1.0 - (16.0 / 2000.0))

    # Perfect prediction -> zero error, R2=1.0
    m_perf = compute_regression_metrics(y_true, y_true)
    assert m_perf["mae"] == pytest.approx(0.0)
    assert m_perf["rmse"] == pytest.approx(0.0)
    assert m_perf["r2"] == pytest.approx(1.0)


def test_evaluate_predictions_breaks_down_cohort_patient_and_zones() -> None:
    y_true = np.array(
        [
            [65.0, 68.0],
            [110.0, 120.0],
            [190.0, 210.0],
            [130.0, 140.0],
        ],
        dtype=np.float32,
    )
    y_pred = np.array(
        [
            [70.0, 75.0],
            [105.0, 115.0],
            [180.0, 200.0],
            [135.0, 145.0],
        ],
        dtype=np.float32,
    )
    meta = pd.DataFrame(
        {
            "cohort": ["T1DM", "T1DM", "T2DM", "T2DM"],
            "pseudo_patient_id": ["T1_aaa", "T1_aaa", "T2_bbb", "T2_ccc"],
        }
    )
    res = evaluate_predictions(y_true, y_pred, metadata=meta, min_patient_samples=2)
    assert set(res["by_cohort"].keys()) == {"T1DM", "T2DM"}
    assert len(res["by_patient"]) == 3
    by_pid = {row["pseudo_patient_id"]: row for row in res["by_patient"]}
    assert by_pid["T1_aaa"]["sufficient_samples"] is True
    assert by_pid["T2_bbb"]["sufficient_samples"] is False
    assert set(res["by_glycemic_zone"]["30m"].keys()) == {
        "hypoglycemia_lt_70",
        "in_range_70_180",
        "hyperglycemia_gt_180",
    }

    h = evaluate_horizons(y_true, y_pred)
    assert h["30m"]["mae"] == pytest.approx(6.25)


def test_data_loader_detects_cross_split_patient_overlap(tmp_path) -> None:
    X = np.ones((2, 16, 1), dtype=np.float32) * 120.0
    y = np.ones((2, 2), dtype=np.float32) * 125.0
    np.savez(tmp_path / "test.npz", X=X, y=y)
    meta = pd.DataFrame(
        {
            "cohort": ["T1DM", "T1DM", "T1DM"],
            "pseudo_patient_id": ["P1", "P1", "P2"],
            "pseudo_session_id": ["S1", "S2", "S2"],
            "split": ["train", "test", "test"],
            "anchor_timestamp": ["2021-01-01T00:00:00", "2021-01-02T00:00:00", "2021-01-02T01:00:00"],
            "target_30m_timestamp": ["2021-01-01T00:30:00", "2021-01-02T00:30:00", "2021-01-02T01:30:00"],
            "target_60m_timestamp": ["2021-01-01T01:00:00", "2021-01-02T01:00:00", "2021-01-02T02:00:00"],
            "target_30m_mg_dl": [125.0, 125.0, 125.0],
            "target_60m_mg_dl": [125.0, 125.0, 125.0],
        }
    )
    meta.to_csv(tmp_path / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="Patient overlap"):
        load_model_a_processed_split(processed_dir=tmp_path, split="test")



class _MockChronos2Pipeline:
    """Offline stand-in matching Chronos2Pipeline.predict_quantiles shapes."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict_quantiles(
        self,
        inputs: np.ndarray,
        prediction_length: int = 4,
        quantile_levels: list[float] | None = None,
        batch_size: int = 64,
        cross_learning: bool = False,
    ):
        import torch

        q_levels = quantile_levels or [0.1, 0.5, 0.9]
        self.calls.append(
            {
                "shape": tuple(inputs.shape),
                "prediction_length": prediction_length,
                "quantile_levels": list(q_levels),
                "batch_size": batch_size,
                "cross_learning": cross_learning,
            }
        )
        # Generate linear trend + offset per step [1..prediction_length] from last reading
        last_val = inputs[:, 0, -1]
        steps = np.arange(1, prediction_length + 1, dtype=np.float32)[None, :]
        med_arr = last_val[:, None] + steps * 2.0  # step 1 (+30m) = +4.0, step 3 (+60m) = +8.0

        quantiles_list = []
        median_list = []
        for i in range(inputs.shape[0]):
            med_t = torch.from_numpy(med_arr[i : i + 1].copy())  # (1, H)
            q_tensors = []
            for q in q_levels:
                offset = (q - 0.5) * 20.0
                q_tensors.append(med_t + offset)
            q_t = torch.stack(q_tensors, dim=-1)  # (1, H, Q)
            quantiles_list.append(q_t)
            median_list.append(med_t)
        return quantiles_list, median_list


def test_chronos2_wrapper_extracts_30m_60m_median_without_cross_learning() -> None:
    mock_pipe = _MockChronos2Pipeline()
    forecaster = Chronos2ZeroShotForecaster(
        pipeline=mock_pipe,
        batch_size=4,
        prediction_length=4,
        horizon_step_indices=(1, 3),
        quantile_levels=(0.1, 0.5, 0.9),
        cross_learning=False,
    )
    X = np.full((6, 16, 1), 110.0, dtype=np.float32)
    X[1, -1, 0] = 150.0
    res = forecaster.predict(X, chunk_size=4)

    assert len(mock_pipe.calls) == 2
    assert mock_pipe.calls[0]["shape"] == (4, 1, 16)
    assert mock_pipe.calls[1]["shape"] == (2, 1, 16)
    assert all(c["cross_learning"] is False for c in mock_pipe.calls)
    assert res.y_pred.shape == (6, 2)
    assert res.y_pred_full_steps.shape == (6, 4)
    # Index 1 (+30m) has +4.0, Index 3 (+60m) has +8.0
    np.testing.assert_allclose(res.y_pred[0], np.array([114.0, 118.0], dtype=np.float32))
    np.testing.assert_allclose(res.y_pred[1], np.array([154.0, 158.0], dtype=np.float32))
    assert res.q_low is not None and res.q_high is not None
    assert np.all(res.q_low < res.y_pred)
    assert np.all(res.y_pred < res.q_high)


def test_chronos2_wrapper_rejects_multifeature_input() -> None:
    forecaster = Chronos2ZeroShotForecaster(pipeline=_MockChronos2Pipeline())
    with pytest.raises(ValueError, match="univariate CGM"):
        forecaster.predict(np.ones((3, 16, 5), dtype=np.float32))


def test_compare_model_metrics_and_patient_join() -> None:
    y_true = np.array([[100.0, 110.0], [120.0, 130.0]], dtype=np.float32)
    y_p = np.array([[90.0, 90.0], [110.0, 110.0]], dtype=np.float32)
    y_c = np.array([[98.0, 106.0], [118.0, 126.0]], dtype=np.float32)
    meta = pd.DataFrame({"cohort": ["T1DM", "T2DM"], "pseudo_patient_id": ["P1", "P2"]})

    mp = evaluate_predictions(y_true, y_p, metadata=meta, min_patient_samples=1)
    mc = evaluate_predictions(y_true, y_c, metadata=meta, min_patient_samples=1)
    comp = compare_model_metrics(mp, mc, y_true, y_p, y_c)
    assert comp["overall"]["30m"]["mae_improvement_pct"] == pytest.approx(80.0)
    assert comp["overall"]["30m"]["chronos2_win_rate_pct"] == pytest.approx(100.0)

    rows = build_patient_comparison_rows(mp, mc)
    assert [r["pseudo_patient_id"] for r in rows] == ["P1", "P2"]
