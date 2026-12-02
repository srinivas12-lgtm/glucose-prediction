"""Model B feature pipeline: fair, leakage-free multi-input predictive features (Phase 3.1).

Corrections enforced:
- Removed `session_has_any_insulin_log` (future-derived session-level leakage).
- Removed `cgm_is_sensor_floor` (unfair extra CGM-derived feature relative to Model A).
- Replaced summed `insulin_sc_iu` with per-formulation s.c. features.
- Replaced summed `oral_agent_dose_mg` with per-medication identity & single-unit dose features.
- Added `meal_bilingual_conflict_flag` while excluding conflicted numeric meal weights.
"""

from __future__ import annotations

import pandas as pd

from src.data.insulin_parser import VERIFIED_SC_FORMULATION_IDS
from src.data.medication_parser import (
    MIXED_OR_AMBIGUOUS_UNIT_MEDICATIONS,
    SINGLE_UNIT_MG_MEDICATIONS,
)

# Retrospective / quality / cohort metadata ONLY — never included in Model B input tensors
MODEL_B_METADATA_COLS: tuple[str, ...] = (
    "cohort",
    "patient_id",
    "pseudo_patient_id",
    "session_id",
    "pseudo_session_id",
    "split",
    "timestamp",
    "segment_id",
    "cgm_status",
    "cgm_is_sensor_floor",
    "session_has_any_insulin_log",
    "glucose_unit",
    "glucose_unit_source",
)

_SC_INSULIN_FEATURES: tuple[str, ...] = tuple(
    col
    for fid in VERIFIED_SC_FORMULATION_IDS
    for col in (f"insulin_sc_{fid}_iu", f"insulin_sc_{fid}_present_flag")
)

_SINGLE_UNIT_MED_FEATURES: tuple[str, ...] = tuple(
    col
    for med in SINGLE_UNIT_MG_MEDICATIONS
    for col in (f"med_{med}_mg", f"med_{med}_present_flag")
)

_MIXED_UNIT_MED_FEATURES: tuple[str, ...] = tuple(
    f"med_{med}_present_flag" for med in MIXED_OR_AMBIGUOUS_UNIT_MEDICATIONS
)

MODEL_B_FEATURES: tuple[str, ...] = (
    ("cgm_mg_dl",)
    + (
        "meal_event_flag",
        "meal_food_weight_g",
        "meal_weight_available_flag",
        "meal_bilingual_conflict_flag",
        "csii_bolus_novolin_r_iu",
        "csii_bolus_present_flag",
        "csii_bolus_confirmed_zero_flag",
        "csii_basal_novolin_r_iu_per_h",
        "csii_basal_present_flag",
        "csii_basal_confirmed_zero_flag",
        "insulin_suspend_flag",
        "insulin_iv_novolin_r_iu",
        "insulin_iv_present_flag",
    )
    + _SC_INSULIN_FEATURES
    + _SINGLE_UNIT_MED_FEATURES
    + _MIXED_UNIT_MED_FEATURES
)

MODEL_B_TARGET_COLS: tuple[str, ...] = (
    "target_30m_mg_dl",
    "target_60m_mg_dl",
    "target_30m_timestamp",
    "target_60m_timestamp",
    "target_30m_status",
    "target_60m_status",
)

FORBIDDEN_MODEL_B_FEATURES: frozenset[str] = frozenset(
    {
        "session_has_any_insulin_log",
        "cgm_is_sensor_floor",
        "insulin_sc_iu",
        "oral_agent_dose_mg",
        "patient_id",
        "pseudo_patient_id",
        "session_id",
        "pseudo_session_id",
        "split",
        "segment_id",
        "target_30m_mg_dl",
        "target_60m_mg_dl",
    }
)

_ZERO_FILL_FLOAT_COLS: tuple[str, ...] = (
    ("meal_food_weight_g", "csii_bolus_novolin_r_iu", "csii_basal_novolin_r_iu_per_h", "insulin_iv_novolin_r_iu")
    + tuple(f"insulin_sc_{fid}_iu" for fid in VERIFIED_SC_FORMULATION_IDS)
    + tuple(f"med_{med}_mg" for med in SINGLE_UNIT_MG_MEDICATIONS)
)


def build_model_b_dataset(
    aligned_sessions: list[pd.DataFrame],
    require_insulin_log: bool = False,
) -> pd.DataFrame:
    """Build the Model B (multi-input) row-level dataset with strict availability audit."""
    overlap = set(MODEL_B_FEATURES) & FORBIDDEN_MODEL_B_FEATURES
    if overlap:
        raise AssertionError(f"Forbidden or leaky features found in MODEL_B_FEATURES: {sorted(overlap)}")

    if not aligned_sessions:
        cols = list(MODEL_B_METADATA_COLS) + list(MODEL_B_FEATURES) + list(MODEL_B_TARGET_COLS)
        return pd.DataFrame(columns=cols)

    combined = pd.concat(aligned_sessions, ignore_index=True)
    if require_insulin_log:
        combined = combined.loc[combined["session_has_any_insulin_log"] == 1].copy()

    selected_cols = list(MODEL_B_METADATA_COLS) + list(MODEL_B_FEATURES) + list(MODEL_B_TARGET_COLS)
    result = combined[selected_cols].copy()

    for col in _ZERO_FILL_FLOAT_COLS:
        result[col] = result[col].fillna(0.0).astype("float64")

    return result.reset_index(drop=True)
