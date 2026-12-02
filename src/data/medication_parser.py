"""Conservative non-insulin oral hypoglycemic medication parser."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.data.schema import MedicationEvent

ORAL_DOSE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|g|ug|mcg)\b", re.IGNORECASE)


def parse_medication_cell(value: Any) -> tuple[float | None, int, str]:
    """Parse non-insulin oral medication doses normalized to mg when unambiguous."""
    if pd.isna(value):
        return None, 0, "missing"

    text = str(value).strip()
    if not text:
        return None, 0, "missing"

    matches = ORAL_DOSE_PATTERN.findall(text)
    if not matches:
        return None, 0, "unparsed"

    total_mg = 0.0
    for num_str, unit in matches:
        val = float(num_str)
        u = unit.lower()
        if u == "g":
            total_mg += val * 1000.0
        elif u in {"ug", "mcg"}:
            total_mg += val / 1000.0
        else:
            total_mg += val
    return round(total_mg, 4), len(matches), "parsed_dose"


def parse_session_medications(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, list[MedicationEvent]]:
    """Parse non-insulin hypoglycemic agent column on a cleaned session DataFrame."""
    df = cleaned_df.copy()
    events: list[MedicationEvent] = []
    doses_mg: list[float | None] = []
    present_flags: list[int] = []
    statuses: list[str] = []

    for idx in df.index:
        raw_med = df.at[idx, "non_insulin_agents"]
        dose_mg, agent_cnt, status = parse_medication_cell(raw_med)
        doses_mg.append(dose_mg)
        present_flags.append(int(status == "parsed_dose"))
        statuses.append(status)

        if status != "missing":
            ts = df.at[idx, "timestamp"]
            ts_str = ts.isoformat() if pd.notna(ts) else str(df.at[idx, "timestamp_raw"])
            events.append(
                MedicationEvent(
                    patient_id=str(df.at[idx, "patient_id"]),
                    session_id=str(df.at[idx, "session_id"]),
                    cohort=str(df.at[idx, "cohort"]),
                    timestamp=ts_str,
                    medication_description=str(raw_med).strip(),
                    parsed_dose_mg=dose_mg,
                    parsed_agent_count=agent_cnt,
                    parsing_status=status,
                    source_file=str(df.at[idx, "source_file"]),
                )
            )

    df["oral_agent_dose_mg"] = pd.Series(doses_mg, dtype="float64")
    df["oral_agent_present_flag"] = present_flags
    df["oral_agent_status"] = statuses
    return df, events
