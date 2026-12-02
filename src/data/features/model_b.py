"""Model B feature pipeline: CGM plus verified meal, insulin, and medication events.

Rules enforced:
- No carbohydrate values inferred from food weight.
- No missing insulin treated as confirmed zero without explicit indicators.
- Bolus, basal, subcutaneous, and intravenous insulin kept separate.
- Excluded/anomalous records never enter numeric dose columns.
"""

from __future__ import annotations

import pandas as pd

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
    "glucose_unit",
    "glucose_unit_source",
)

MODEL_B_FEATURES: tuple[str, ...] = (
    "cgm_mg_dl",
    "cgm_is_sensor_floor",
    "meal_event_flag",
    "meal_food_weight_g",
    "meal_weight_available_flag",
    "insulin_sc_iu",
    "insulin_sc_present_flag",
    "csii_bolus_iu",
    "csii_bolus_present_flag",
    "csii_bolus_confirmed_zero_flag",
    "csii_basal_iu_per_h",
    "csii_basal_present_flag",
    "csii_basal_confirmed_zero_flag",
    "insulin_suspend_flag",
    "insulin_iv_iu",
    "insulin_iv_present_flag",
    "oral_agent_dose_mg",
    "oral_agent_present_flag",
    "session_has_any_insulin_log",
)

MODEL_B_TARGET_COLS: tuple[str, ...] = (
    "target_30m_mg_dl",
    "target_60m_mg_dl",
    "target_30m_timestamp",
    "target_60m_timestamp",
    "target_30m_status",
    "target_60m_status",
)

_ZERO_FILL_WHEN_MISSING: tuple[str, ...] = (
    "meal_food_weight_g",
    "insulin_sc_iu",
    "csii_bolus_iu",
    "csii_basal_iu_per_h",
    "insulin_iv_iu",
    "oral_agent_dose_mg",
)


def build_model_b_dataset(
    aligned_sessions: list[pd.DataFrame],
    require_insulin_log: bool = False,
) -> pd.DataFrame:
    """Build the Model B (multi-input) row-level dataset across sessions.

    Numeric event fields are paired with explicit `*_present_flag` and
    `*_confirmed_zero_flag` columns so missingness is never conflated with zero.
    """
    if not aligned_sessions:
        cols = list(MODEL_B_METADATA_COLS) + list(MODEL_B_FEATURES) + list(MODEL_B_TARGET_COLS)
        return pd.DataFrame(columns=cols)

    combined = pd.concat(aligned_sessions, ignore_index=True)
    if require_insulin_log:
        combined = combined.loc[combined["session_has_any_insulin_log"] == 1].copy()

    selected_cols = list(MODEL_B_METADATA_COLS) + list(MODEL_B_FEATURES) + list(MODEL_B_TARGET_COLS)
    result = combined[selected_cols].copy()

    result["cgm_is_sensor_floor"] = result["cgm_is_sensor_floor"].astype(int)
    for col in _ZERO_FILL_WHEN_MISSING:
        result[col] = result[col].fillna(0.0).astype("float64")

    return result.reset_index(drop=True)
