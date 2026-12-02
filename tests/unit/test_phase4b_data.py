"""Unit tests for Phase 4B continuous CGM series, 4-step targets, and patient isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

from src.data.chronos2_finetune_data import (
    build_sliding_evaluation_windows,
    extract_continuous_segments,
    prepare_phase4b_finetune_data,
    verify_patient_disjointness,
)


def _make_synthetic_aligned_df() -> pd.DataFrame:
    rows = []
    specs = [
        # (cohort, patient_id, pseudo_pid, session_id, pseudo_sid, split, seg_id, n_steps, base, step_start_min)
        ("T1DM", "1001_0", "T1_p1", "1001_0_s1", "T1_s1", "train", 0, 25, 110.0, 0),
        ("T1DM", "1001_0", "T1_p1", "1001_0_s1", "T1_s1", "train", -1, 1, 999.0, 25 * 15),  # gap marker skipped
        ("T1DM", "1001_0", "T1_p1", "1001_0_s1", "T1_s1", "train", 1, 22, 200.0, 30 * 15),
        ("T2DM", "2001_0", "T2_p2", "2001_0_s1", "T2_s2", "val", 0, 23, 140.0, 0),
        ("T2DM", "2002_0", "T2_p3", "2002_0_s1", "T2_s3", "test", 0, 21, 170.0, 0),
    ]
    base_ts = pd.Timestamp("2022-01-01 00:00:00")
    for cohort, pid, ppid, sid, psid, split, seg_id, n_steps, base_val, start_min in specs:
        for k in range(n_steps):
            ts = base_ts + pd.Timedelta(minutes=start_min + 15 * k)
            rows.append(
                {
                    "cohort": cohort,
                    "patient_id": pid,
                    "pseudo_patient_id": ppid,
                    "session_id": sid,
                    "pseudo_session_id": psid,
                    "split": split,
                    "timestamp": ts.isoformat(),
                    "segment_id": seg_id,
                    "cgm_mg_dl": float(base_val + k),
                }
            )
    return pd.DataFrame(rows)


def test_continuous_segments_never_cross_gaps_or_sessions() -> None:
    df = _make_synthetic_aligned_df()
    train_segs = extract_continuous_segments(df, split="train", context_length=16, prediction_length=4, min_past=16)
    assert len(train_segs) == 2
    assert len(train_segs[0].values) == 25 and train_segs[0].n_eligible_windows == 6
    assert len(train_segs[1].values) == 22 and train_segs[1].n_eligible_windows == 3
    # Ensure gap outlier 999.0 was never included
    assert all(float(s.values.max()) < 300.0 for s in train_segs)
    # Ensure val/test patients did not enter train segments
    assert {s.pseudo_patient_id for s in train_segs} == {"T1_p1"}


def test_four_step_future_targets_and_timestamps_for_validation() -> None:
    df = _make_synthetic_aligned_df()
    wins, targets_30_60, meta = build_sliding_evaluation_windows(df, split="val", context_length=16, prediction_length=4)
    # 23 steps -> 23 - 20 + 1 = 4 windows
    assert wins.shape == (4, 1, 20)
    # First window context = 140..155, future 4 steps = [156 (+15m), 157 (+30m), 158 (+45m), 159 (+60m)]
    np.testing.assert_allclose(wins[0, 0, :16], np.arange(140.0, 156.0, dtype=np.float32))
    np.testing.assert_allclose(wins[0, 0, 16:20], np.array([156.0, 157.0, 158.0, 159.0], dtype=np.float32))
    # Step 2 (index 1 -> 157) = 30m, step 4 (index 3 -> 159) = 60m
    np.testing.assert_allclose(targets_30_60[0], np.array([157.0, 159.0], dtype=np.float32))

    anc = pd.to_datetime(meta["anchor_timestamp"])
    t30 = pd.to_datetime(meta["target_30m_timestamp"])
    t60 = pd.to_datetime(meta["target_60m_timestamp"])
    assert ((t30 - anc).dt.total_seconds() / 60.0 == 30.0).all()
    assert ((t60 - anc).dt.total_seconds() / 60.0 == 60.0).all()


def test_patient_disjointness_catches_visit_leakage(tmp_path) -> None:
    df = _make_synthetic_aligned_df()
    bad = df.copy()
    bad.loc[bad["split"] == "val", "patient_id"] = "1001_V1"  # same base patient 1001 across train and val!
    bad.loc[bad["split"] == "train", "patient_id"] = "1001_V0"
    with pytest.raises(ValueError, match="overlap"):
        verify_patient_disjointness(bad)

    csv_path = tmp_path / "aligned.csv"
    df.to_csv(csv_path, index=False)
    bundle = prepare_phase4b_finetune_data(aligned_csv_path=csv_path, model_a_processed_dir=None)
    assert len(bundle.train_series) == 2
    assert bundle.val_windows.shape == (4, 1, 20)

    # Verify Chronos2Dataset generates (B, 16) context and (B, 4) targets
    np.random.seed(42)
    ds = Chronos2Dataset(
        inputs=bundle.train_series,
        context_length=16,
        prediction_length=4,
        batch_size=4,
        output_patch_size=16,
        min_past=16,
        mode=DatasetMode.TRAIN,
    )
    batch = next(iter(ds))
    assert tuple(batch["context"].shape) == (4, 16)
    assert tuple(batch["future_target"].shape) == (4, 4)
