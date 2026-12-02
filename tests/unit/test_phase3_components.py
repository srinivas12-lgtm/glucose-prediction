"""Unit tests for Phase 3 adapters, parsers, cleaning, timestamps, splits, and features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.adapters import ShanghaiT1DMAdapter, ShanghaiT2DMAdapter
from src.data.adapters.base import map_raw_column
from src.data.cleaning import clean_session
from src.data.features import MODEL_A_FEATURES, MODEL_B_FEATURES, build_model_a_dataset, build_model_b_dataset
from src.data.insulin_parser import parse_session_insulin
from src.data.meal_parser import parse_meal_entry, parse_session_meals
from src.data.medication_parser import parse_medication_components, parse_session_medications
from src.data.sequence_generator import build_matched_cohort_bundles, generate_sequences
from src.data.splitting import assign_patient_splits, verify_zero_patient_overlap
from src.data.timestamps import align_session_timestamps
from src.data.validation import validate_session


def _write_synthetic_excel(path: Path, columns: list[str], rows: list[list[object]], sheet_name: str) -> None:
    df = pd.DataFrame(rows, columns=columns)
    df.to_excel(path, index=False, sheet_name=sheet_name)


def test_t1dm_and_t2dm_adapters_and_header_variants(tmp_path: Path) -> None:
    t1_dir = tmp_path / "Shanghai_T1DM"
    t2_dir = tmp_path / "Shanghai_T2DM"
    t1_dir.mkdir()
    t2_dir.mkdir()

    std_cols = [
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
    var_cols = [
        "Date",
        "CGM ",
        "CBG ",
        "Blood Ketone ",
        "Dietary intake",
        "进食量",
        "Insulin dose - s.c.",
        "Non-insulin hypoglycemic agents",
        "CSII - bolus insulin (Novolin R  IU)",
        "胰岛素泵基础量 (Novolin R, IU / H)",
        "Insulin dose - i.v.",
    ]
    sample_row = [["2025-01-01 08:00:00", 120.0, None, None, "Bread 50g", "面包50g", None, None, 2.0, 0.5, None]]

    _write_synthetic_excel(t1_dir / "9001_0_20250101.xlsx", std_cols, sample_row, "9001_0_20250101")
    _write_synthetic_excel(t2_dir / "9002_0_20250102.xlsx", var_cols, sample_row, "wrong_sheet_tab")
    (t1_dir / ".DS_Store").write_bytes(b"junk")

    t1_sessions = ShanghaiT1DMAdapter(t1_dir).load_all()
    t2_sessions = ShanghaiT2DMAdapter(t2_dir).load_all()

    assert len(t1_sessions) == 1
    assert t1_sessions[0].patient_id == "9001"
    assert t1_sessions[0].unit_status == "explicit_header"

    assert len(t2_sessions) == 1
    assert t2_sessions[0].patient_id == "9002"
    assert t2_sessions[0].sheet_matches_filename is False
    assert t2_sessions[0].unit_status == "inferred_range_unverified"
    assert t2_sessions[0].zh_header_variant == "进食量"
    assert "cgm" in t2_sessions[0].dataframe.columns
    assert "csii_basal" in t2_sessions[0].dataframe.columns


def test_map_raw_column_preserves_unknown_column() -> None:
    canon, status, _, _ = map_raw_column("Unexpected Sensor Col")
    assert canon is None
    assert status == "unknown"


def test_validation_and_cleaning_preserve_floor_and_flag_anomalies(tmp_path: Path) -> None:
    t2_dir = tmp_path / "Shanghai_T2DM"
    t2_dir.mkdir()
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
    rows = [
        ["2025-01-01 08:00:00", 39.6, None, None, None, None, None, None, 0.0, 0.5, None],
        ["2025-01-01 08:15:00", None, None, None, None, None, None, None, None, None, None],
        ["2025-01-01 08:15:00", 120.0, None, None, None, None, None, None, None, None, None],  # duplicate ts
        ["2025-01-01 08:22:00", 130.0, None, None, None, None, None, None, None, None, None],  # irregular 7m
        ["2025-01-01 09:07:00", 140.0, None, None, None, None, None, None, None, None, None],  # long gap 45m
    ]
    _write_synthetic_excel(t2_dir / "9010_0_20250101.xlsx", cols, rows, "9010_0_20250101")
    sess = ShanghaiT2DMAdapter(t2_dir).load_all()[0]

    val_rep = validate_session(sess)
    assert val_rep.sensor_floor_rows == 1
    assert val_rep.missing_cgm_rows == 1
    assert val_rep.duplicate_timestamps == 1
    assert val_rep.long_gap_count == 1
    assert val_rep.irregular_interval_count == 3  # 0m dup, 7m short, 45m gap

    cleaned, audit = clean_session(sess)
    assert cleaned.loc[0, "cgm_mg_dl"] == 39.6
    assert cleaned.loc[0, "cgm_status"] == "sensor_floor"
    assert pd.isna(cleaned.loc[1, "cgm_mg_dl"])  # missing CGM is NOT replaced with 0
    assert cleaned.loc[1, "cgm_status"] == "missing"
    assert cleaned["is_duplicate_timestamp"].sum() == 1
    assert len(audit) == 2  # 1 duplicate timestamp + 1 missing CGM preserved as NaN


def test_meal_parser_placeholders_fasting_and_unitless() -> None:
    assert parse_meal_entry("data not available", "未记录").parsing_status == "placeholder_missing"
    assert parse_meal_entry("Fasting for medical examination", "空腹检查").parsing_status == "fasting_note"
    res_w = parse_meal_entry("Rice 100g\nSpinach 150 g", "米饭100g\n菠菜150g")
    assert res_w.parsing_status == "parsed_weight"
    assert res_w.parsed_food_weight_g == 250.0
    assert res_w.weight_unit == "g"

    res_u = parse_meal_entry("1 loaf of bread", "面包")
    assert res_u.parsing_status == "unitless_meal"
    assert res_u.parsed_food_weight_g is None


def test_insulin_and_medication_parsers_distinguish_zero_missing_and_anomalies(tmp_path: Path) -> None:
    t2_dir = tmp_path / "Shanghai_T2DM"
    t2_dir.mkdir()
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
    rows = [
        ["2025-01-01 08:00:00", 120.0, None, None, None, None, "Humulin R, 2 IU, insulin degludec, 12 IU", "acarbose 50 mg, metformin 0.5 g", 0.0, 0.4, None],
        ["2025-01-01 08:15:00", 125.0, None, None, None, None, None, None, "acarbose 50 mg", "temporarily suspend insulin delivery", "CSII - basal insulin (Novolin R, IU / H)"],
        ["2025-01-01 08:30:00", 130.0, None, None, None, None, None, None, None, None, "500ml 0.9% sodium chloride, 6 IU Novolin R"],
    ]
    _write_synthetic_excel(t2_dir / "9020_0_20250101.xlsx", cols, rows, "9020_0_20250101")
    sess = ShanghaiT2DMAdapter(t2_dir).load_all()[0]
    cleaned, _ = clean_session(sess)
    meal_df, _ = parse_session_meals(cleaned)
    ins_df, ins_events = parse_session_insulin(meal_df)
    med_df, med_events = parse_session_medications(ins_df)

    # Row 0: confirmed zero bolus vs missing; separate s.c. formulations & oral meds
    assert ins_df.loc[0, "csii_bolus_confirmed_zero_flag"] == 1
    assert ins_df.loc[0, "csii_bolus_present_flag"] == 1
    assert ins_df.loc[0, "csii_bolus_novolin_r_iu"] == 0.0
    assert ins_df.loc[0, "insulin_sc_humulin_r_iu"] == 2.0
    assert ins_df.loc[0, "insulin_sc_insulin_degludec_iu"] == 12.0
    assert med_df.loc[0, "med_acarbose_mg"] == 50.0
    assert med_df.loc[0, "med_metformin_present_flag"] == 1
    assert len(med_events) == 2

    # Row 1: anomalous medication in bolus, suspend in basal, stray header in iv
    assert ins_df.loc[1, "csii_bolus_status"] == "anomalous_medication"
    assert ins_df.loc[1, "csii_bolus_present_flag"] == 0
    assert ins_df.loc[1, "csii_basal_status"] == "suspend_event"
    assert ins_df.loc[1, "insulin_suspend_flag"] == 1
    assert ins_df.loc[1, "insulin_iv_status"] == "stray_header"

    # Row 2: missing bolus is NOT confirmed zero
    assert ins_df.loc[2, "csii_bolus_status"] == "missing"
    assert ins_df.loc[2, "csii_bolus_confirmed_zero_flag"] == 0
    assert ins_df.loc[2, "insulin_iv_novolin_r_iu"] == 6.0
    assert len(ins_events) > 0

    comps = parse_medication_components("sitagliptin 100 mg, metformin 0.5 g")
    assert comps == [("sitagliptin", 100.0, "mg", "parsed_dose"), ("metformin", 0.5, "g", "parsed_dose")]


def test_patient_level_splitting_has_zero_overlap() -> None:
    meta = []
    for i in range(1, 13):
        meta.append({"cohort": "T1DM", "patient_id": f"10{i:02d}", "pseudo_patient_id": f"T1_{i}", "session_id": f"10{i:02d}_0", "pseudo_session_id": f"T1_{i}_V0"})
    # Multi-visit patient 1001
    meta.append({"cohort": "T1DM", "patient_id": "1001", "pseudo_patient_id": "T1_1", "session_id": "1001_1", "pseudo_session_id": "T1_1_V1"})
    for j in range(1, 21):
        meta.append({"cohort": "T2DM", "patient_id": f"20{j:02d}", "pseudo_patient_id": f"T2_{j}", "session_id": f"20{j:02d}_0", "pseudo_session_id": f"T2_{j}_V0"})
    meta.append({"cohort": "T2DM", "patient_id": "2001", "pseudo_patient_id": "T2_1", "session_id": "2001_1", "pseudo_session_id": "T2_1_V1"})

    p2s, records = assign_patient_splits(meta, seed=42)
    verify_zero_patient_overlap(p2s)
    multi = [r for r in records if r.pseudo_patient_id in {"T1_1", "T2_1"}]
    assert len(multi) == 2
    assert all(r.session_count == 2 for r in multi)


def test_timestamp_targets_gap_blocking_and_model_a_b_isolation(tmp_path: Path) -> None:
    t2_dir = tmp_path / "Shanghai_T2DM"
    t2_dir.mkdir()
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
    # Build 10 rows before a 45-min gap, then 10 rows after
    ts1 = pd.date_range("2025-01-01 08:00:00", periods=10, freq="15min")
    ts2 = pd.date_range("2025-01-01 11:00:00", periods=10, freq="15min")  # 45m gap from 10:15
    rows = []
    for k, t in enumerate(list(ts1) + list(ts2)):
        rows.append([t, 100.0 + k * 5.0, None, None, "Bread 50g" if k == 2 else None, None, "Novolin R, 4 IU" if k == 1 else None, None, None, None, None])

    _write_synthetic_excel(t2_dir / "9030_0_20250101.xlsx", cols, rows, "9030_0_20250101")
    sess = ShanghaiT2DMAdapter(t2_dir).load_all()[0]
    cleaned, _ = clean_session(sess)
    meal_df, _ = parse_session_meals(cleaned)
    ins_df, _ = parse_session_insulin(meal_df)
    med_df, _ = parse_session_medications(ins_df)
    aligned, stats = align_session_timestamps(med_df)
    aligned["split"] = "train"

    assert stats.long_gap_intervals == 1
    assert stats.contiguous_segments == 2
    # Anchor at index 7 (09:45) cannot target 10:45 across the 10:15->11:00 gap
    assert pd.isna(aligned.loc[7, "target_60m_mg_dl"])
    assert aligned.loc[7, "target_60m_status"] == "unaligned_or_crosses_gap"
    # Anchor at index 0 (08:00) aligns to 08:30 (110.0) and 09:00 (120.0)
    assert aligned.loc[0, "target_30m_mg_dl"] == 110.0
    assert aligned.loc[0, "target_60m_mg_dl"] == 120.0

    a_df = build_model_a_dataset([aligned])
    b_df = build_model_b_dataset([aligned], require_insulin_log=True)

    assert MODEL_A_FEATURES == ("cgm_mg_dl",)
    assert "meal_event_flag" not in a_df.columns
    assert "insulin_sc_novolin_r_iu" not in a_df.columns
    assert "meal_event_flag" in b_df.columns and "insulin_sc_novolin_r_iu" in b_df.columns

    # Lookback=60 min (4 steps): sequences must never cross the gap and must have zero future leakage
    a_seq = generate_sequences(a_df, MODEL_A_FEATURES, lookback_minutes=60, name="a")
    b_seq = generate_sequences(b_df, MODEL_B_FEATURES, lookback_minutes=60, name="b")
    assert a_seq.X.shape[1:] == (4, 1)
    assert b_seq.X.shape[1:] == (4, len(MODEL_B_FEATURES))
    assert len(a_seq.X) == 6  # 3 valid anchors in seg 0 (indices 3,4,5) + 3 in seg 1 (indices 13,14,15)

    # Verify matched cohort consistency
    a_full, a_m, b_m = build_matched_cohort_bundles(a_df, b_df, MODEL_A_FEATURES, MODEL_B_FEATURES, lookback_minutes=60)
    assert len(a_full.X) == len(a_m.X) == len(b_m.X) == 6
    assert np.allclose(a_m.y, b_m.y)
