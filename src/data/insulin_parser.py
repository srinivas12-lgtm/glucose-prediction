"""Formulation-preserving insulin parser for s.c., CSII bolus, CSII basal, and i.v.

Rules enforced (Phase 3.1):
- Preserve insulin formulation identity (`insulin_type`) and route (`insulin_route`).
- Never sum different insulin formulations into a single numerical dose.
- Preserve confirmed zero doses separately from missing values.
- Flag unknown formulations as `unknown` without guessing and exclude from numeric Model B inputs.
- Retain known anomalies (`acarbose 50 mg`, stray header, suspend events) for traceability.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.data.schema import InsulinEvent

SUSPEND_PHRASE = "temporarily suspend insulin delivery"
SC_SEGMENT_PATTERN = re.compile(
    r"^\s*(?P<name>.+?)(?:,|\s)+\s*(?P<dose>\d+(?:\.\d+)?)\s*(?P<unit>IU)\s*$",
    re.IGNORECASE,
)
IV_DOSE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(IU)\s+([A-Za-z0-9\s\-/]+?)(?:,|$)", re.IGNORECASE)

# Explicit verified formulation mapping (no cross-formulation equivalence assumed)
CANONICAL_SC_FORMULATIONS: dict[str, str] = {
    "novolin r": "novolin_r",
    "humulin r": "humulin_r",
    "gansulin r": "gansulin_r",
    "insulin aspart": "insulin_aspart",
    "insulin glulisine": "insulin_glulisine",
    "novolin 30r": "novolin_30r",
    "novolin 50r": "novolin_50r",
    "humulin 70/30": "humulin_70_30",
    "gansulin 40r": "gansulin_40r",
    "scilin m30": "scilin_m30",
    "insulin aspart 70/30": "insulin_aspart_70_30",
    "insulin glargine": "insulin_glargine",
    "insulin glarigine": "insulin_glargine",  # verified source spelling variant
    "insulin detemir": "insulin_detemir",
    "insulin degludec": "insulin_degludec",
}

VERIFIED_SC_FORMULATION_IDS: tuple[str, ...] = (
    "novolin_r",
    "humulin_r",
    "gansulin_r",
    "insulin_aspart",
    "insulin_glulisine",
    "novolin_30r",
    "novolin_50r",
    "humulin_70_30",
    "gansulin_40r",
    "scilin_m30",
    "insulin_aspart_70_30",
    "insulin_glargine",
    "insulin_detemir",
    "insulin_degludec",
)


def canonicalize_insulin_name(raw_name: str) -> str:
    """Normalize whitespace/casing and return a verified insulin ID or 'unknown'."""
    cleaned = re.sub(r"\s+", " ", raw_name.replace("\xa0", " ")).strip().rstrip(",").strip()
    return CANONICAL_SC_FORMULATIONS.get(cleaned.lower(), "unknown")


def _split_sc_components(text: str) -> list[str]:
    """Split multi-drug s.c. entries such as `Humulin R, 2 IU, insulin degludec, 12 IU`."""
    normalized = re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()
    # Split on semicolon or comma immediately following `IU`
    parts = re.split(r"\s*;\s*|(?<=IU)\s*,\s*", normalized, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


def parse_csii_cell(value: Any, route: str) -> tuple[str, float | None, str | None, str]:
    """Parse one CSII bolus or basal cell while preserving confirmed zero vs missing."""
    unit = "IU" if route == "csii_bolus" else "IU/h"
    if pd.isna(value):
        return "novolin_r", None, None, "missing"

    text = str(value).strip()
    if not text:
        return "novolin_r", None, None, "missing"

    numeric = pd.to_numeric(value, errors="coerce")
    if pd.notna(numeric):
        val = float(numeric)
        if val < 0:
            return "novolin_r", None, unit, "invalid_negative"
        if val == 0.0:
            return "novolin_r", 0.0, unit, "confirmed_zero"
        return "novolin_r", val, unit, "valid_numeric"

    lower = text.lower()
    if SUSPEND_PHRASE in lower:
        return "novolin_r", None, unit, "suspend_event"
    if "acarbose" in lower or "metformin" in lower or "mg" in lower:
        return "unknown", None, None, "anomalous_medication"
    return "unknown", None, None, "unparsed_non_numeric"


def parse_sc_components(value: Any) -> list[tuple[str, float | None, str | None, str]]:
    """Parse an s.c. insulin cell into one tuple `(insulin_type, dose, unit, status)` per drug."""
    if pd.isna(value):
        return [("unknown", None, None, "missing")]

    text = str(value).strip()
    if not text:
        return [("unknown", None, None, "missing")]

    if SUSPEND_PHRASE in text.lower():
        return [("unknown", None, "IU", "suspend_event")]

    components = _split_sc_components(text)
    parsed: list[tuple[str, float | None, str | None, str]] = []
    for comp in components:
        match = SC_SEGMENT_PATTERN.match(comp)
        if not match:
            parsed.append(("unknown", None, None, "unparsed"))
            continue
        raw_drug = match.group("name")
        dose = float(match.group("dose"))
        unit = "IU"
        canon_id = canonicalize_insulin_name(raw_drug)
        if dose < 0:
            parsed.append((canon_id, None, unit, "invalid_negative"))
        elif canon_id == "unknown":
            parsed.append(("unknown", dose, unit, "unknown_formulation"))
        elif dose == 0.0:
            parsed.append((canon_id, 0.0, unit, "confirmed_zero"))
        else:
            parsed.append((canon_id, dose, unit, "valid_freetext_parsed"))
    return parsed


def parse_iv_cell(value: Any) -> tuple[str, float | None, str | None, str]:
    """Parse an intravenous insulin entry preserving formulation identity."""
    if pd.isna(value):
        return "unknown", None, None, "missing"

    text = re.sub(r"\s+", " ", str(value).replace("\xa0", " ")).strip()
    if not text:
        return "unknown", None, None, "missing"

    if text.startswith("CSII -"):
        return "unknown", None, None, "stray_header"

    if SUSPEND_PHRASE in text.lower():
        return "unknown", None, "IU", "suspend_event"

    match = IV_DOSE_PATTERN.search(text)
    if not match:
        return "unknown", None, None, "unparsed"

    dose = float(match.group(1))
    canon_id = canonicalize_insulin_name(match.group(3))
    if dose < 0:
        return canon_id, None, "IU", "invalid_negative"
    if canon_id == "unknown":
        return "unknown", dose, "IU", "unknown_formulation"
    if dose == 0.0:
        return canon_id, 0.0, "IU", "confirmed_zero"
    return canon_id, dose, "IU", "valid_freetext_parsed"


def parse_session_insulin(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, list[InsulinEvent]]:
    """Parse all four insulin routes preserving individual formulations and confirmed zeros."""
    df = cleaned_df.copy()
    n = len(df)
    events: list[InsulinEvent] = []

    sc_doses: dict[str, list[float]] = {fid: [0.0] * n for fid in VERIFIED_SC_FORMULATION_IDS}
    sc_present: dict[str, list[int]] = {fid: [0] * n for fid in VERIFIED_SC_FORMULATION_IDS}
    sc_unknown_flags = [0] * n

    bolus_doses: list[float] = [0.0] * n
    bolus_present: list[int] = [0] * n
    bolus_zero: list[int] = [0] * n
    bolus_status_col: list[str] = ["missing"] * n

    basal_rates: list[float] = [0.0] * n
    basal_present: list[int] = [0] * n
    basal_zero: list[int] = [0] * n
    basal_status_col: list[str] = ["missing"] * n

    iv_doses: list[float] = [0.0] * n
    iv_present: list[int] = [0] * n
    iv_status_col: list[str] = ["missing"] * n

    suspend_flags: list[int] = [0] * n
    row_has_any_valid_insulin = [0] * n

    for pos, idx in enumerate(df.index):
        ts = df.at[idx, "timestamp"]
        ts_str = ts.isoformat() if pd.notna(ts) else str(df.at[idx, "timestamp_raw"])
        pid = str(df.at[idx, "patient_id"])
        sid = str(df.at[idx, "session_id"])
        cohort = str(df.at[idx, "cohort"])
        src = str(df.at[idx, "source_file"])

        # 1. Subcutaneous insulin (may contain multiple formulations on one timestamp)
        raw_sc = df.at[idx, "insulin_sc"]
        sc_items = parse_sc_components(raw_sc)
        for ins_type, dose, unit, status in sc_items:
            if status != "missing":
                events.append(
                    InsulinEvent(
                        patient_id=pid,
                        session_id=sid,
                        cohort=cohort,
                        timestamp=ts_str,
                        insulin_type=ins_type,
                        insulin_route="sc",
                        dose_value=dose,
                        dose_unit=unit,
                        event_status=status,
                        original_description=str(raw_sc).strip(),
                        source_file=src,
                    )
                )
            if status in {"valid_freetext_parsed", "confirmed_zero"} and ins_type in sc_doses and dose is not None:
                sc_doses[ins_type][pos] += float(dose)
                sc_present[ins_type][pos] = 1
                row_has_any_valid_insulin[pos] = 1
            elif status == "unknown_formulation":
                sc_unknown_flags[pos] = 1
            elif status == "suspend_event":
                suspend_flags[pos] = 1

        # 2. CSII bolus (Novolin R, IU)
        raw_bol = df.at[idx, "csii_bolus"]
        b_type, d_bol, u_bol, st_bol = parse_csii_cell(raw_bol, "csii_bolus")
        bolus_status_col[pos] = st_bol
        if st_bol != "missing":
            events.append(
                InsulinEvent(pid, sid, cohort, ts_str, b_type, "csii_bolus", d_bol, u_bol, st_bol, str(raw_bol).strip(), src)
            )
        if st_bol in {"valid_numeric", "confirmed_zero"} and d_bol is not None:
            bolus_doses[pos] = float(d_bol)
            bolus_present[pos] = 1
            bolus_zero[pos] = int(st_bol == "confirmed_zero")
            row_has_any_valid_insulin[pos] = 1
        elif st_bol == "suspend_event":
            suspend_flags[pos] = 1

        # 3. CSII basal (Novolin R, IU/h)
        raw_bas = df.at[idx, "csii_basal"]
        bas_type, d_bas, u_bas, st_bas = parse_csii_cell(raw_bas, "csii_basal")
        basal_status_col[pos] = st_bas
        if st_bas != "missing":
            events.append(
                InsulinEvent(pid, sid, cohort, ts_str, bas_type, "csii_basal", d_bas, u_bas, st_bas, str(raw_bas).strip(), src)
            )
        if st_bas in {"valid_numeric", "confirmed_zero"} and d_bas is not None:
            basal_rates[pos] = float(d_bas)
            basal_present[pos] = 1
            basal_zero[pos] = int(st_bas == "confirmed_zero")
            row_has_any_valid_insulin[pos] = 1
        elif st_bas == "suspend_event":
            suspend_flags[pos] = 1

        # 4. Intravenous insulin (Novolin R, IU)
        raw_iv = df.at[idx, "insulin_iv"]
        iv_type, d_iv, u_iv, st_iv = parse_iv_cell(raw_iv)
        iv_status_col[pos] = st_iv
        if st_iv != "missing":
            events.append(
                InsulinEvent(pid, sid, cohort, ts_str, iv_type, "iv", d_iv, u_iv, st_iv, str(raw_iv).strip(), src)
            )
        if st_iv in {"valid_freetext_parsed", "confirmed_zero"} and iv_type == "novolin_r" and d_iv is not None:
            iv_doses[pos] = float(d_iv)
            iv_present[pos] = 1
            row_has_any_valid_insulin[pos] = 1
        elif st_iv == "suspend_event":
            suspend_flags[pos] = 1

    for fid in VERIFIED_SC_FORMULATION_IDS:
        df[f"insulin_sc_{fid}_iu"] = pd.Series(sc_doses[fid], dtype="float64")
        df[f"insulin_sc_{fid}_present_flag"] = sc_present[fid]

    df["insulin_sc_unknown_event_flag"] = sc_unknown_flags

    df["csii_bolus_novolin_r_iu"] = pd.Series(bolus_doses, dtype="float64")
    df["csii_bolus_present_flag"] = bolus_present
    df["csii_bolus_confirmed_zero_flag"] = bolus_zero
    df["csii_bolus_status"] = bolus_status_col

    df["csii_basal_novolin_r_iu_per_h"] = pd.Series(basal_rates, dtype="float64")
    df["csii_basal_present_flag"] = basal_present
    df["csii_basal_confirmed_zero_flag"] = basal_zero
    df["csii_basal_status"] = basal_status_col

    df["insulin_iv_novolin_r_iu"] = pd.Series(iv_doses, dtype="float64")
    df["insulin_iv_present_flag"] = iv_present
    df["insulin_iv_status"] = iv_status_col

    df["insulin_suspend_flag"] = suspend_flags
    # Retrospective session-level metadata ONLY — excluded from Model B predictive inputs
    df["session_has_any_insulin_log"] = int(any(row_has_any_valid_insulin))
    return df, events
