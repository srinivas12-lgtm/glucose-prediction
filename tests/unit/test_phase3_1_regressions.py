"""Phase 3.1 regression tests for feature leakage, fair comparison, and event fidelity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.adapters import ShanghaiT2DMAdapter
from src.data.cleaning import clean_session
from src.data.features.model_a import MODEL_A_FEATURES, build_model_a_dataset
from src.data.features.model_b import (
    FORBIDDEN_MODEL_B_FEATURES,
    MODEL_B_FEATURES,
    build_model_b_dataset,
)
from src.data.insulin_parser import parse_sc_components, parse_session_insulin
from src.data.meal_parser import parse_meal_entry, parse_session_meals
from src.data.medication_parser import parse_medication_components, parse_session_medications
from src.data.sequence_generator import generate_sequences
from src.data.timestamps import align_session_timestamps


def _make_session_df(rows: list[list[object]], tmp_path: Path, name: str = "9099_0_20250101.xlsx") -> pd.DataFrame:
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
    t2_dir = tmp_path / "Shanghai_T2DM"
    t2_dir.mkdir(exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_excel(t2_dir / name, index=False, sheet_name=Path(name).stem)
    sess = ShanghaiT2DMAdapter(t2_dir).load_session(t2_dir / name)
    cleaned, _ = clean_session(sess)
    meal_df, _ = parse_session_meals(cleaned)
    ins_df, _ = parse_session_insulin(meal_df)
    med_df, _ = parse_session_medications(ins_df)
    aligned, _ = align_session_timestamps(med_df)
    aligned["split"] = "train"
    return aligned


def test_leakage_and_unfair_features_excluded_from_model_b(tmp_path: Path) -> None:
    assert "session_has_any_insulin_log" not in MODEL_B_FEATURES
    assert "cgm_is_sensor_floor" not in MODEL_B_FEATURES
    assert "insulin_sc_iu" not in MODEL_B_FEATURES
    assert "oral_agent_dose_mg" not in MODEL_B_FEATURES
    assert not (set(MODEL_B_FEATURES) & FORBIDDEN_MODEL_B_FEATURES)
    assert MODEL_A_FEATURES[0] == MODEL_B_FEATURES[0] == "cgm_mg_dl"

    # Event occurs ONLY at future index 15 (after anchor index 7 at 09:45)
    ts = pd.date_range("2025-01-01 08:00:00", periods=20, freq="15min")
    rows = []
    for k, t in enumerate(ts):
        meal = "Rice 100 g" if k == 15 else None
        ins = "Novolin R, 6 IU" if k == 15 else None
        rows.append([t, 39.6 if k == 0 else 110.0 + k, None, None, meal, meal, ins, None, None, None, None])

    aligned = _make_session_df(rows, tmp_path)
    a_df = build_model_a_dataset([aligned])
    b_df = build_model_b_dataset([aligned], require_insulin_log=True)

    # Retrospective metadata stays available in dataframe metadata, NOT in predictive tensors
    assert "session_has_any_insulin_log" in b_df.columns
    assert "cgm_is_sensor_floor" in b_df.columns

    b_seq = generate_sequences(b_df, MODEL_B_FEATURES, lookback_minutes=60, name="b_leak_check")
    a_seq = generate_sequences(a_df, MODEL_A_FEATURES, lookback_minutes=60, name="a_leak_check")
    assert b_seq.X.shape[2] == len(MODEL_B_FEATURES)
    assert np.allclose(a_seq.X[:, :, 0], b_seq.X[:, :, 0])

    # Anchor at 09:45 (index 7) has 15:00/11:45 future event at index 15 -> must be 0 in lookback window
    meal_idx = MODEL_B_FEATURES.index("meal_event_flag")
    novolin_idx = MODEL_B_FEATURES.index("insulin_sc_novolin_r_iu")
    row_anchor_0945 = b_seq.metadata.index[b_seq.metadata["anchor_timestamp"] == "2025-01-01T09:45:00"][0]
    assert np.all(b_seq.X[row_anchor_0945, :, meal_idx] == 0.0)
    assert np.all(b_seq.X[row_anchor_0945, :, novolin_idx] == 0.0)


def test_insulin_formulations_and_routes_never_aggregated() -> None:
    parsed = parse_sc_components("Humulin R, 2 IU, insulin degludec, 12 IU")
    assert parsed == [
        ("humulin_r", 2.0, "IU", "valid_freetext_parsed"),
        ("insulin_degludec", 12.0, "IU", "valid_freetext_parsed"),
    ]
    parsed_semi = parse_sc_components("insulin detemir, 6 IU; Novolin R, 4 IU")
    assert parsed_semi == [
        ("insulin_detemir", 6.0, "IU", "valid_freetext_parsed"),
        ("novolin_r", 4.0, "IU", "valid_freetext_parsed"),
    ]
    parsed_unk = parse_sc_components("MysteryInsulin X, 5 IU")
    assert parsed_unk == [("unknown", 5.0, "IU", "unknown_formulation")]


def test_oral_medications_preserve_identity_and_original_units() -> None:
    comps = parse_medication_components("acarbose 50 mg, metformin 0.5 g, empagliflozin 10 g")
    assert comps == [
        ("acarbose", 50.0, "mg", "parsed_dose"),
        ("metformin", 0.5, "g", "parsed_dose"),
        ("empagliflozin", 10.0, "g", "parsed_dose"),
    ]
    combo = parse_medication_components("sitagliptinphosphate/metforminhydrochloride tablets 50 mg / 500 mg")
    assert combo == [("sitagliptinphosphate/metforminhydrochloride", None, None, "ambiguous_combination")]
    unk = parse_medication_components("experimentaldrug 20 mg")
    assert unk == [("unknown", 20.0, "mg", "unknown_medication")]


def test_bilingual_meal_parsing_cases_a_through_e() -> None:
    # Case A: English placeholder + Chinese real meal
    case_a = parse_meal_entry("data not available", "米饭 100克\n鸡蛋 50克")
    assert case_a.bilingual_status == "zh_only_valid"
    assert case_a.parsing_status == "parsed_weight"
    assert case_a.parsed_food_weight_g == 150.0
    assert case_a.bilingual_conflict is False

    # Case B: English real meal + Chinese placeholder
    case_b = parse_meal_entry("Bread 60 g", "未记录")
    assert case_b.bilingual_status == "en_only_valid"
    assert case_b.parsing_status == "parsed_weight"
    assert case_b.parsed_food_weight_g == 60.0
    assert case_b.bilingual_conflict is False

    # Case C: Same meal in both languages -> single aligned record, no conflict
    case_c = parse_meal_entry("Steamed bun 100 g\nYogurt 50 g", "馒头100克\n酸奶50克")
    assert case_c.bilingual_status == "bilingual_aligned"
    assert case_c.parsed_food_weight_g == 150.0
    assert case_c.bilingual_conflict is False

    # Case D: Different meals/quantities -> conflict flagged, conflicting weight excluded
    case_d = parse_meal_entry("Steamed bread 25 g\nEgg 60 g", "馒头25g\n鸡蛋50g")
    assert case_d.bilingual_status == "bilingual_conflict"
    assert case_d.bilingual_conflict is True
    assert case_d.parsed_food_weight_g is None

    case_d_unitless = parse_meal_entry("Roast pork", "烤肉400g")
    assert case_d_unitless.bilingual_status == "bilingual_conflict"
    assert case_d_unitless.bilingual_conflict is True

    # Case E: Both placeholders
    case_e = parse_meal_entry("data not available", "未记录")
    assert case_e.bilingual_status == "both_placeholder_missing"
    assert case_e.parsing_status == "placeholder_missing"
    assert case_e.parsed_food_weight_g is None
