"""Integration test for the end-to-end Phase 3 preprocessing and sequence pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.pipeline import run_preprocessing, run_sequence_generation


def _make_synthetic_cohort(
    raw_dir: Path,
    cohort_folder: str,
    prefix: str,
    n_patients: int,
    with_insulin: bool,
) -> None:
    folder = raw_dir / cohort_folder
    folder.mkdir(parents=True, exist_ok=True)
    cols = [
        "Date",
        "CGM (mg / dl)",
        "CBG (mg / dl)",
        "Blood Ketone (mmol / L)",
        "Dietary intake",
        "饮食",
        "Insulin dose - s.c.",
        "Non-insulin hypoglycemic agents",
        "CSII - bolus insulin (Novolin R, IU)",
        "CSII - basal insulin (Novolin R, IU / H)",
        "Insulin dose - i.v.",
    ]
    for p in range(1, n_patients + 1):
        visits = [0, 1] if p == 1 else [0]
        for v in visits:
            ts = pd.date_range(f"2025-02-0{v+1} 08:00:00", periods=30, freq="15min")
            rows = []
            for k, t in enumerate(ts):
                cgm = None if (p == 2 and k == 12) else (39.6 if k == 0 else 110.0 + k)
                meal = "Rice 100g" if k == 4 else ("data not available" if k == 6 else None)
                ins_sc = "Novolin R, 4 IU" if (with_insulin and k == 3) else None
                oral = "metformin 0.5 g" if (not with_insulin and k == 5) else None
                rows.append([t, cgm, None, None, meal, meal, ins_sc, oral, None, None, None])
            stem = f"{prefix}{p:02d}_{v}_2025020{v+1}"
            pd.DataFrame(rows, columns=cols).to_excel(folder / f"{stem}.xlsx", index=False, sheet_name=stem)


def test_end_to_end_phase3_pipeline_on_synthetic_cohorts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    interim_dir = tmp_path / "interim"
    processed_dir = tmp_path / "processed"

    _make_synthetic_cohort(raw_dir, "Shanghai_T1DM", "10", n_patients=4, with_insulin=True)
    _make_synthetic_cohort(raw_dir, "Shanghai_T2DM", "20", n_patients=6, with_insulin=True)
    _make_synthetic_cohort(raw_dir, "Shanghai_T2DM", "21", n_patients=4, with_insulin=False)

    prep_summary = run_preprocessing(raw_dir=raw_dir, interim_dir=interim_dir, seed=42)
    assert prep_summary["sessions_loaded"] == 17  # 5 T1DM + 7 T2DM w/ ins + 5 T2DM w/o ins
    assert prep_summary["unique_patients"] == 14
    assert prep_summary["model_b_matched_sessions"] == 12  # 5 T1DM + 7 T2DM w/ insulin

    # Verify zero patient overlap across splits
    splits_df = pd.read_csv(interim_dir / "patient_splits.csv")
    train_p = set(splits_df.loc[splits_df["split"] == "train", "pseudo_patient_id"])
    val_p = set(splits_df.loc[splits_df["split"] == "val", "pseudo_patient_id"])
    test_p = set(splits_df.loc[splits_df["split"] == "test", "pseudo_patient_id"])
    assert not (train_p & val_p)
    assert not (train_p & test_p)
    assert not (val_p & test_p)

    seq_summary = run_sequence_generation(
        interim_dir=interim_dir,
        processed_dir=processed_dir,
        lookback_minutes=120,
        candidate_lookbacks=(60, 120),
    )
    a_full_m = seq_summary["model_a_full"]
    a_match_m = seq_summary["model_a_matched"]
    b_match_m = seq_summary["model_b_matched"]

    assert a_full_m["X_shape"][0] > a_match_m["X_shape"][0]
    assert a_match_m["X_shape"][0] == b_match_m["X_shape"][0]
    assert a_match_m["X_shape"][1:] == [8, 1]
    assert b_match_m["X_shape"][1] == 8
    assert b_match_m["X_shape"][2] > 1

    # Verify NPZ files and metadata alignment
    a_meta = pd.read_csv(processed_dir / "model_a_matched" / "metadata.csv")
    b_meta = pd.read_csv(processed_dir / "model_b_matched" / "metadata.csv")
    assert a_meta.equals(b_meta)

    a_train = np.load(processed_dir / "model_a_matched" / "train.npz")
    b_train = np.load(processed_dir / "model_b_matched" / "train.npz")
    assert np.allclose(a_train["y"], b_train["y"])
