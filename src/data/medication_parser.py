"""Medication-identity-preserving oral hypoglycemic agent parser (Phase 3.1).

Rules enforced:
- Preserve medication identity (`medication_name`), dose (`dose_value`), and original `dose_unit`.
- Never sum different medications into a single numerical feature.
- Never convert between `g` and `mg` or infer unit equivalence (source typos such as
  `empagliflozin 10 g` and `voglibose 0.2 g` exist).
- Exclude unknown/ambiguous/mixed-unit doses from Model B numerical dose columns while
  preserving all parsed events for traceability.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.data.schema import MedicationEvent

AGENT_DOSE_PATTERN = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9\-\s/]*?)(?:,|\s)+\s*(?P<dose>\d+(?:\.\d+)?)\s*(?P<unit>mg|g|ug|mcg)\s*$",
    re.IGNORECASE,
)

# Verified single-agent medication identities observed in dataset
VERIFIED_MEDICATION_NAMES: tuple[str, ...] = (
    "acarbose",
    "canagliflozin",
    "dapagliflozin",
    "empagliflozin",
    "gliclazide",
    "glimepiride",
    "gliquidone",
    "linagliptin",
    "liraglutide",
    "metformin",
    "pioglitazone",
    "repaglinide",
    "sitagliptin",
    "voglibose",
)

# Medications with 100% consistent single `mg` unit across all raw observations
SINGLE_UNIT_MG_MEDICATIONS: tuple[str, ...] = (
    "acarbose",
    "canagliflozin",
    "dapagliflozin",
    "gliclazide",
    "glimepiride",
    "gliquidone",
    "liraglutide",
    "pioglitazone",
    "repaglinide",
)

# Medications with mixed `g`/`mg` units or probable source unit typos (`10 g`, `0.2 g`):
# identity flag retained, numeric dose excluded from Model B pending resolution
MIXED_OR_AMBIGUOUS_UNIT_MEDICATIONS: tuple[str, ...] = (
    "empagliflozin",
    "linagliptin",
    "metformin",
    "sitagliptin",
    "voglibose",
)


def parse_medication_components(value: Any) -> list[tuple[str, float | None, str | None, str]]:
    """Parse one medication cell into individual `(name, dose, unit, status)` records."""
    if pd.isna(value):
        return [("unknown", None, None, "missing")]

    raw_text = re.sub(r"\s+", " ", str(value).replace("\xa0", " ")).strip()
    if not raw_text:
        return [("unknown", None, None, "missing")]

    # Handle fixed-dose combination tablet without splitting or guessing equivalence
    if "sitagliptinphosphate/metforminhydrochloride" in raw_text.lower():
        return [("sitagliptinphosphate/metforminhydrochloride", None, None, "ambiguous_combination")]

    # Split multi-agent entries (`acarbose 50 mg, metformin 0.5 g`) while keeping `acarbose, 50 mg` intact
    raw_parts = [p.strip() for p in raw_text.split(",") if p.strip()]
    parts: list[str] = []
    for piece in raw_parts:
        if parts and re.match(r"^\d", piece):
            parts[-1] = f"{parts[-1]} {piece}"
        else:
            parts.append(piece)
    results: list[tuple[str, float | None, str | None, str]] = []

    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        match = AGENT_DOSE_PATTERN.match(piece)
        if not match:
            results.append(("unknown", None, None, "unparsed"))
            continue

        raw_name = re.sub(r"\s+", " ", match.group("name")).strip().lower()
        dose = float(match.group("dose"))
        unit = match.group("unit").lower()

        if raw_name not in VERIFIED_MEDICATION_NAMES:
            results.append(("unknown", dose, unit, "unknown_medication"))
        elif dose < 0:
            results.append((raw_name, None, unit, "invalid_negative"))
        elif dose == 0.0:
            results.append((raw_name, 0.0, unit, "confirmed_zero"))
        else:
            results.append((raw_name, dose, unit, "parsed_dose"))

    return results if results else [("unknown", None, None, "unparsed")]


def parse_session_medications(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, list[MedicationEvent]]:
    """Parse non-insulin hypoglycemic agent column into per-medication features and events."""
    df = cleaned_df.copy()
    n = len(df)
    events: list[MedicationEvent] = []

    med_present: dict[str, list[int]] = {m: [0] * n for m in VERIFIED_MEDICATION_NAMES}
    single_unit_doses: dict[str, list[float]] = {m: [0.0] * n for m in SINGLE_UNIT_MG_MEDICATIONS}
    ambiguous_or_unknown_flags = [0] * n

    for pos, idx in enumerate(df.index):
        raw_med = df.at[idx, "non_insulin_agents"]
        items = parse_medication_components(raw_med)
        ts = df.at[idx, "timestamp"]
        ts_str = ts.isoformat() if pd.notna(ts) else str(df.at[idx, "timestamp_raw"])
        pid = str(df.at[idx, "patient_id"])
        sid = str(df.at[idx, "session_id"])
        cohort = str(df.at[idx, "cohort"])
        src = str(df.at[idx, "source_file"])

        for med_name, dose, unit, status in items:
            if status != "missing":
                events.append(
                    MedicationEvent(
                        patient_id=pid,
                        session_id=sid,
                        cohort=cohort,
                        timestamp=ts_str,
                        medication_name=med_name,
                        dose_value=dose,
                        dose_unit=unit,
                        event_status=status,
                        original_description=str(raw_med).strip(),
                        source_file=src,
                    )
                )

            if status in {"parsed_dose", "confirmed_zero"} and med_name in med_present:
                med_present[med_name][pos] = 1
                if med_name in single_unit_doses and unit == "mg" and dose is not None:
                    single_unit_doses[med_name][pos] += float(dose)
            elif status in {"ambiguous_combination", "unknown_medication", "unparsed"}:
                ambiguous_or_unknown_flags[pos] = 1

    for m in SINGLE_UNIT_MG_MEDICATIONS:
        df[f"med_{m}_mg"] = pd.Series(single_unit_doses[m], dtype="float64")
        df[f"med_{m}_present_flag"] = med_present[m]

    for m in MIXED_OR_AMBIGUOUS_UNIT_MEDICATIONS:
        df[f"med_{m}_present_flag"] = med_present[m]

    df["med_ambiguous_or_unknown_flag"] = ambiguous_or_unknown_flags
    return df, events
