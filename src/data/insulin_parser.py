"""Conservative insulin parser separating s.c., CSII bolus, CSII basal, and i.v.

Explicitly distinguishes:
- valid_numeric / valid_freetext_parsed
- confirmed_zero (explicit 0 / 0.0 recorded)
- suspend_event ("temporarily suspend insulin delivery")
- anomalous_medication ("acarbose 50 mg" misplaced in bolus column)
- stray_header ("CSII - basal insulin ..." misplaced in i.v. column)
- missing (NaN — never converted to confirmed zero)
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.data.schema import InsulinEvent

IU_DOSE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*IU\b", re.IGNORECASE)
SUSPEND_PHRASE = "temporarily suspend insulin delivery"


def parse_csii_cell(value: Any, insulin_type: str) -> tuple[float | None, str | None, str]:
    """Parse one CSII bolus or basal cell while preserving confirmed zero vs missing."""
    unit = "IU" if insulin_type == "csii_bolus" else "IU/h"
    if pd.isna(value):
        return None, None, "missing"

    text = str(value).strip()
    if not text:
        return None, None, "missing"

    numeric = pd.to_numeric(value, errors="coerce")
    if pd.notna(numeric):
        val = float(numeric)
        if val < 0:
            return None, unit, "invalid_negative"
        if val == 0.0:
            return 0.0, unit, "confirmed_zero"
        return val, unit, "valid_numeric"

    lower = text.lower()
    if SUSPEND_PHRASE in lower:
        return None, unit, "suspend_event"
    if "acarbose" in lower or "metformin" in lower or "mg" in lower:
        return None, None, "anomalous_medication"
    return None, None, "unparsed_non_numeric"


def parse_freetext_insulin_cell(value: Any, insulin_type: str) -> tuple[float | None, str | None, str]:
    """Parse free-text subcutaneous or intravenous insulin entries (`IU`)."""
    if pd.isna(value):
        return None, None, "missing"

    text = str(value).strip()
    if not text:
        return None, None, "missing"

    if insulin_type == "iv" and text.startswith("CSII -"):
        return None, None, "stray_header"

    if SUSPEND_PHRASE in text.lower():
        return None, "IU", "suspend_event"

    matches = IU_DOSE_PATTERN.findall(text)
    if matches:
        total_iu = sum(float(m) for m in matches)
        if total_iu == 0.0:
            return 0.0, "IU", "confirmed_zero"
        return round(total_iu, 3), "IU", "valid_freetext_parsed"

    return None, None, "unparsed"


def parse_session_insulin(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, list[InsulinEvent]]:
    """Parse all four insulin columns on a cleaned session DataFrame."""
    df = cleaned_df.copy()
    events: list[InsulinEvent] = []

    sc_doses, sc_present, sc_status = [], [], []
    bolus_doses, bolus_present, bolus_zero, bolus_status = [], [], [], []
    basal_rates, basal_present, basal_zero, basal_status = [], [], [], []
    iv_doses, iv_present, iv_status = [], [], []
    suspend_flags = []

    for idx in df.index:
        ts = df.at[idx, "timestamp"]
        ts_str = ts.isoformat() if pd.notna(ts) else str(df.at[idx, "timestamp_raw"])
        pid = str(df.at[idx, "patient_id"])
        sid = str(df.at[idx, "session_id"])
        cohort = str(df.at[idx, "cohort"])
        src = str(df.at[idx, "source_file"])

        # 1. s.c. insulin
        raw_sc = df.at[idx, "insulin_sc"]
        d_sc, u_sc, st_sc = parse_freetext_insulin_cell(raw_sc, "sc")
        sc_doses.append(d_sc)
        sc_present.append(int(st_sc in {"valid_freetext_parsed", "confirmed_zero"}))
        sc_status.append(st_sc)
        if st_sc != "missing":
            events.append(InsulinEvent(pid, sid, cohort, ts_str, "sc", d_sc, u_sc, st_sc, str(raw_sc).strip(), src))

        # 2. CSII bolus
        raw_bol = df.at[idx, "csii_bolus"]
        d_bol, u_bol, st_bol = parse_csii_cell(raw_bol, "csii_bolus")
        bolus_doses.append(d_bol)
        bolus_present.append(int(st_bol in {"valid_numeric", "confirmed_zero"}))
        bolus_zero.append(int(st_bol == "confirmed_zero"))
        bolus_status.append(st_bol)
        if st_bol != "missing":
            events.append(InsulinEvent(pid, sid, cohort, ts_str, "csii_bolus", d_bol, u_bol, st_bol, str(raw_bol).strip(), src))

        # 3. CSII basal
        raw_bas = df.at[idx, "csii_basal"]
        d_bas, u_bas, st_bas = parse_csii_cell(raw_bas, "csii_basal")
        basal_rates.append(d_bas)
        basal_present.append(int(st_bas in {"valid_numeric", "confirmed_zero"}))
        basal_zero.append(int(st_bas == "confirmed_zero"))
        basal_status.append(st_bas)
        if st_bas != "missing":
            events.append(InsulinEvent(pid, sid, cohort, ts_str, "csii_basal", d_bas, u_bas, st_bas, str(raw_bas).strip(), src))

        # 4. i.v. insulin
        raw_iv = df.at[idx, "insulin_iv"]
        d_iv, u_iv, st_iv = parse_freetext_insulin_cell(raw_iv, "iv")
        iv_doses.append(d_iv)
        iv_present.append(int(st_iv in {"valid_freetext_parsed", "confirmed_zero"}))
        iv_status.append(st_iv)
        if st_iv != "missing":
            events.append(InsulinEvent(pid, sid, cohort, ts_str, "iv", d_iv, u_iv, st_iv, str(raw_iv).strip(), src))

        suspend_flags.append(int("suspend_event" in {st_sc, st_bol, st_bas, st_iv}))

    df["insulin_sc_iu"] = pd.Series(sc_doses, dtype="float64")
    df["insulin_sc_present_flag"] = sc_present
    df["insulin_sc_status"] = sc_status

    df["csii_bolus_iu"] = pd.Series(bolus_doses, dtype="float64")
    df["csii_bolus_present_flag"] = bolus_present
    df["csii_bolus_confirmed_zero_flag"] = bolus_zero
    df["csii_bolus_status"] = bolus_status

    df["csii_basal_iu_per_h"] = pd.Series(basal_rates, dtype="float64")
    df["csii_basal_present_flag"] = basal_present
    df["csii_basal_confirmed_zero_flag"] = basal_zero
    df["csii_basal_status"] = basal_status

    df["insulin_iv_iu"] = pd.Series(iv_doses, dtype="float64")
    df["insulin_iv_present_flag"] = iv_present
    df["insulin_iv_status"] = iv_status

    df["insulin_suspend_flag"] = suspend_flags
    has_session_insulin = int(any(sc_present) or any(bolus_present) or any(basal_present) or any(iv_present))
    df["session_has_any_insulin_log"] = has_session_insulin
    return df, events
