"""Session-level validation utilities for normalized ShanghaiT1DM/T2DM tables."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.data.adapters.base import LoadedSession

SENSOR_FLOOR_MG_DL = 39.6
PLAUSIBLE_MIN_MG_DL = 20.0
PLAUSIBLE_MAX_MG_DL = 600.0
NOMINAL_INTERVAL_MINUTES = 15.0
JITTER_TOLERANCE_MINUTES = 0.05
LONG_GAP_THRESHOLD_MINUTES = 15.05


@dataclass(frozen=True)
class SessionValidationReport:
    """Before-cleaning validation metrics for one loaded session."""

    cohort: str
    pseudo_patient_id: str
    pseudo_session_id: str
    total_rows: int
    missing_timestamps: int
    invalid_timestamps: int
    duplicate_timestamps: int
    missing_cgm_rows: int
    non_numeric_cgm_rows: int
    implausible_cgm_rows: int
    sensor_floor_rows: int
    valid_cgm_rows: int
    irregular_interval_count: int
    subsecond_jitter_count: int
    long_gap_count: int
    invalid_event_timestamp_rows: int
    non_numeric_csii_bolus_rows: int
    non_numeric_csii_basal_rows: int
    stray_iv_header_rows: int
    unexpected_columns: str
    unit_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_session(
    session: LoadedSession,
    plausible_min: float = PLAUSIBLE_MIN_MG_DL,
    plausible_max: float = PLAUSIBLE_MAX_MG_DL,
    nominal_minutes: float = NOMINAL_INTERVAL_MINUTES,
    jitter_tol_minutes: float = JITTER_TOLERANCE_MINUTES,
) -> SessionValidationReport:
    """Run read-only validation checks across timestamps, CGM, and event fields."""
    df = session.dataframe

    raw_ts = df["timestamp"]
    missing_ts = int(raw_ts.isna().sum())
    parsed_ts = pd.to_datetime(raw_ts, errors="coerce")
    invalid_ts = int(parsed_ts.isna().sum()) - missing_ts
    valid_ts = parsed_ts.dropna()
    duplicate_ts = int(valid_ts.duplicated().sum())

    ordered_ts = valid_ts.sort_values()
    if len(ordered_ts) >= 2:
        diffs = ordered_ts.diff().dropna().dt.total_seconds() / 60.0
        abs_err = (diffs - nominal_minutes).abs()
        jitter_count = int(((abs_err > 1e-6) & (abs_err <= jitter_tol_minutes)).sum())
        irregular_count = int((abs_err > jitter_tol_minutes).sum())
        long_gap_count = int((diffs > (nominal_minutes + jitter_tol_minutes)).sum())
    else:
        jitter_count = 0
        irregular_count = 0
        long_gap_count = 0

    raw_cgm = df["cgm"]
    missing_cgm = int(raw_cgm.isna().sum())
    num_cgm = pd.to_numeric(raw_cgm, errors="coerce")
    non_numeric_cgm = int(num_cgm.isna().sum()) - missing_cgm
    valid_num = num_cgm.dropna()
    implausible_cgm = int(((valid_num < plausible_min) | (valid_num > plausible_max)).sum())
    sensor_floor = int((valid_num == SENSOR_FLOOR_MG_DL).sum())
    valid_cgm_rows = int(len(valid_num) - implausible_cgm)

    # Check if any non-null event row lacks a valid timestamp
    event_cols = [
        "dietary_intake",
        "dietary_intake_zh",
        "insulin_sc",
        "non_insulin_agents",
        "csii_bolus",
        "csii_basal",
        "insulin_iv",
    ]
    has_any_event = df[event_cols].notna().any(axis=1)
    invalid_event_ts = int((has_any_event & parsed_ts.isna()).sum())

    bolus_nonnull = df["csii_bolus"].dropna()
    bolus_nonnum = int(pd.to_numeric(bolus_nonnull, errors="coerce").isna().sum())

    basal_nonnull = df["csii_basal"].dropna()
    basal_nonnum = int(pd.to_numeric(basal_nonnull, errors="coerce").isna().sum())

    iv_nonnull = df["insulin_iv"].dropna().astype(str).str.strip()
    stray_iv = int(iv_nonnull.str.startswith("CSII -").sum())

    return SessionValidationReport(
        cohort=session.cohort,
        pseudo_patient_id=session.pseudo_patient_id,
        pseudo_session_id=session.pseudo_session_id,
        total_rows=int(len(df)),
        missing_timestamps=missing_ts,
        invalid_timestamps=invalid_ts,
        duplicate_timestamps=duplicate_ts,
        missing_cgm_rows=missing_cgm,
        non_numeric_cgm_rows=non_numeric_cgm,
        implausible_cgm_rows=implausible_cgm,
        sensor_floor_rows=sensor_floor,
        valid_cgm_rows=valid_cgm_rows,
        irregular_interval_count=irregular_count,
        subsecond_jitter_count=jitter_count,
        long_gap_count=long_gap_count,
        invalid_event_timestamp_rows=invalid_event_ts,
        non_numeric_csii_bolus_rows=bolus_nonnum,
        non_numeric_csii_basal_rows=basal_nonnum,
        stray_iv_header_rows=stray_iv,
        unexpected_columns=";".join(session.unexpected_columns),
        unit_status=session.unit_status,
    )
