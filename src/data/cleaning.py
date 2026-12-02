"""Conservative data cleaning utilities with full audit logging.

Rules enforced:
- Never replace missing CGM readings with zero.
- Preserve valid 39.6 mg/dL sensor-floor readings.
- Do not interpolate across gaps.
- Do not silently drop rows; log every flagged, excluded, or transformed record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.data.adapters.base import LoadedSession
from src.data.validation import PLAUSIBLE_MAX_MG_DL, PLAUSIBLE_MIN_MG_DL, SENSOR_FLOOR_MG_DL


@dataclass(frozen=True)
class CleaningAuditEntry:
    """Explicit trace record for any cleaned, flagged, or excluded row/field."""

    cohort: str
    pseudo_patient_id: str
    pseudo_session_id: str
    row_index: int
    timestamp: str
    field: str
    action: str
    reason: str
    original_value: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_session(
    session: LoadedSession,
    plausible_min: float = PLAUSIBLE_MIN_MG_DL,
    plausible_max: float = PLAUSIBLE_MAX_MG_DL,
) -> tuple[pd.DataFrame, list[CleaningAuditEntry]]:
    """Produce a cleaned canonical session DataFrame plus explicit audit records."""
    df = session.dataframe.copy()
    audit: list[CleaningAuditEntry] = []

    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    df["timestamp_raw"] = df["timestamp"].astype(str)
    df["timestamp"] = parsed_ts

    # Flag invalid/missing timestamps (without silently dropping)
    bad_ts_mask = df["timestamp"].isna()
    for idx in df.index[bad_ts_mask]:
        audit.append(
            CleaningAuditEntry(
                cohort=session.cohort,
                pseudo_patient_id=session.pseudo_patient_id,
                pseudo_session_id=session.pseudo_session_id,
                row_index=int(idx),
                timestamp=str(df.at[idx, "timestamp_raw"]),
                field="timestamp",
                action="flagged_invalid_timestamp",
                reason="missing_or_unparseable_timestamp",
                original_value=str(df.at[idx, "timestamp_raw"]),
            )
        )

    # Sort chronologically (preserving original order on ties) and mark duplicate timestamps
    df = df.sort_values(by="timestamp", kind="mergesort", na_position="last").reset_index(drop=True)
    dup_mask = df["timestamp"].notna() & df["timestamp"].duplicated(keep="first")
    df["is_duplicate_timestamp"] = dup_mask
    for idx in df.index[dup_mask]:
        audit.append(
            CleaningAuditEntry(
                cohort=session.cohort,
                pseudo_patient_id=session.pseudo_patient_id,
                pseudo_session_id=session.pseudo_session_id,
                row_index=int(idx),
                timestamp=df.at[idx, "timestamp"].isoformat(),
                field="timestamp",
                action="flagged_duplicate_timestamp",
                reason="duplicate_chronological_timestamp",
                original_value=df.at[idx, "timestamp"].isoformat(),
            )
        )

    # Parse CGM conservatively: never replace missing with 0; preserve 39.6 sensor floor
    raw_cgm = df["cgm"]
    num_cgm = pd.to_numeric(raw_cgm, errors="coerce")
    cgm_status: list[str] = []
    cgm_clean: list[float | None] = []
    is_floor: list[bool] = []

    for idx in df.index:
        orig_val = raw_cgm.at[idx]
        val = num_cgm.at[idx]
        ts_val = df.at[idx, "timestamp"]
        ts_str = ts_val.isoformat() if pd.notna(ts_val) else str(df.at[idx, "timestamp_raw"])

        if pd.isna(orig_val):
            cgm_status.append("missing")
            cgm_clean.append(None)
            is_floor.append(False)
            audit.append(
                CleaningAuditEntry(
                    cohort=session.cohort,
                    pseudo_patient_id=session.pseudo_patient_id,
                    pseudo_session_id=session.pseudo_session_id,
                    row_index=int(idx),
                    timestamp=ts_str,
                    field="cgm",
                    action="preserved_missing_na",
                    reason="missing_cgm_reading",
                    original_value="NaN",
                )
            )
        elif pd.isna(val):
            cgm_status.append("non_numeric")
            cgm_clean.append(None)
            is_floor.append(False)
            audit.append(
                CleaningAuditEntry(
                    cohort=session.cohort,
                    pseudo_patient_id=session.pseudo_patient_id,
                    pseudo_session_id=session.pseudo_session_id,
                    row_index=int(idx),
                    timestamp=ts_str,
                    field="cgm",
                    action="excluded_non_numeric_to_na",
                    reason="non_numeric_cgm_value",
                    original_value=str(orig_val),
                )
            )
        elif float(val) < plausible_min or float(val) > plausible_max:
            cgm_status.append("implausible")
            cgm_clean.append(None)
            is_floor.append(False)
            audit.append(
                CleaningAuditEntry(
                    cohort=session.cohort,
                    pseudo_patient_id=session.pseudo_patient_id,
                    pseudo_session_id=session.pseudo_session_id,
                    row_index=int(idx),
                    timestamp=ts_str,
                    field="cgm",
                    action="excluded_implausible_to_na",
                    reason=f"outside_plausible_range_{plausible_min}_{plausible_max}",
                    original_value=str(orig_val),
                )
            )
        elif float(val) == SENSOR_FLOOR_MG_DL:
            cgm_status.append("sensor_floor")
            cgm_clean.append(float(val))
            is_floor.append(True)
        else:
            cgm_status.append("valid")
            cgm_clean.append(float(val))
            is_floor.append(False)

    df["cgm_mg_dl"] = pd.Series(cgm_clean, dtype="float64")
    df["cgm_status"] = cgm_status
    df["cgm_is_sensor_floor"] = is_floor
    df["glucose_unit"] = "mg/dL"
    df["glucose_unit_source"] = session.unit_status
    df["cohort"] = session.cohort
    df["patient_id"] = session.patient_id
    df["session_id"] = session.session_id
    df["pseudo_patient_id"] = session.pseudo_patient_id
    df["pseudo_session_id"] = session.pseudo_session_id
    df["source_file"] = session.source_file
    df["zh_header_variant"] = session.zh_header_variant

    return df, audit
