"""Model A feature pipeline: strict historical CGM glucose baseline only.

Explicitly excludes meals, insulin, oral medications, sensor-floor flags,
session-level retrospective flags, demographics, calendar/time features, and patient IDs.
"""

from __future__ import annotations

import pandas as pd

MODEL_A_METADATA_COLS: tuple[str, ...] = (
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
    "glucose_unit",
    "glucose_unit_source",
)

MODEL_A_FEATURES: tuple[str, ...] = ("cgm_mg_dl",)

MODEL_A_TARGET_COLS: tuple[str, ...] = (
    "target_30m_mg_dl",
    "target_60m_mg_dl",
    "target_30m_timestamp",
    "target_60m_timestamp",
    "target_30m_status",
    "target_60m_status",
)


def build_model_a_dataset(aligned_sessions: list[pd.DataFrame]) -> pd.DataFrame:
    """Build the Model A (strict CGM-only) row-level dataset across sessions."""
    if not aligned_sessions:
        cols = list(MODEL_A_METADATA_COLS) + list(MODEL_A_FEATURES) + list(MODEL_A_TARGET_COLS)
        return pd.DataFrame(columns=cols)

    combined = pd.concat(aligned_sessions, ignore_index=True)
    selected_cols = list(MODEL_A_METADATA_COLS) + list(MODEL_A_FEATURES) + list(MODEL_A_TARGET_COLS)
    result = combined[selected_cols].copy()

    forbidden = {
        "cgm_is_sensor_floor",
        "session_has_any_insulin_log",
        "meal_event_flag",
        "meal_food_weight_g",
        "csii_bolus_novolin_r_iu",
        "csii_basal_novolin_r_iu_per_h",
        "insulin_iv_novolin_r_iu",
        "hour",
        "day_of_week",
    }
    overlap = set(MODEL_A_FEATURES) & forbidden
    if overlap:
        raise AssertionError(f"Model A contaminated with forbidden features: {overlap}")

    return result
