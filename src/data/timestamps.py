"""Timestamp alignment, gap segmentation, and actual-timestamp target matching."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimestampAlignmentStats:
    """Summary of timestamp intervals and target alignment for one session."""

    cohort: str
    pseudo_patient_id: str
    pseudo_session_id: str
    total_rows: int
    exact_15m_intervals: int
    subsecond_jitter_intervals: int
    short_irregular_intervals: int
    long_gap_intervals: int
    contiguous_segments: int
    aligned_30m_targets: int
    aligned_60m_targets: int
    both_targets_aligned: int
    rejected_30m_non_aligned: int
    rejected_60m_non_aligned: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def align_session_timestamps(
    df: pd.DataFrame,
    nominal_minutes: float = 15.0,
    jitter_tol_minutes: float = 0.05,
    max_gap_minutes: float = 15.05,
) -> tuple[pd.DataFrame, TimestampAlignmentStats]:
    """Compute actual timestamp deltas, classify intervals, and assign contiguous segments.

    Segments break across long gaps (> max_gap_minutes), short irregular steps,
    duplicate/invalid timestamps, or missing CGM readings so downstream windows
    never cross missing or non-grid regions.
    """
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], format="mixed", errors="coerce")
    out["timestamp"] = ts

    deltas = ts.diff().dt.total_seconds() / 60.0
    out["delta_minutes"] = deltas

    interval_status: list[str] = []
    segment_ids: list[int] = []
    current_seg = 0

    exact_cnt = 0
    jitter_cnt = 0
    short_cnt = 0
    gap_cnt = 0

    prev_valid_cgm = False
    for i, idx in enumerate(out.index):
        t_val = ts.at[idx]
        is_dup = bool(out.at[idx, "is_duplicate_timestamp"]) if "is_duplicate_timestamp" in out.columns else False
        cgm_ok = pd.notna(out.at[idx, "cgm_mg_dl"])
        d_val = deltas.at[idx]

        if pd.isna(t_val) or is_dup:
            status = "invalid_or_duplicate"
            current_seg += 1
        elif i == 0 or pd.isna(d_val):
            status = "first_row"
            if not cgm_ok:
                current_seg += 1
        else:
            err = abs(float(d_val) - nominal_minutes)
            if err < 1e-6:
                status = "nominal_exact"
                exact_cnt += 1
            elif err <= jitter_tol_minutes:
                status = "nominal_jitter"
                jitter_cnt += 1
            elif float(d_val) > max_gap_minutes:
                status = "long_gap"
                gap_cnt += 1
            else:
                status = "short_irregular"
                short_cnt += 1

            if status in {"long_gap", "short_irregular"} or (not cgm_ok) or (not prev_valid_cgm):
                current_seg += 1

        interval_status.append(status)
        segment_ids.append(current_seg if cgm_ok and pd.notna(t_val) and not is_dup else -1)
        prev_valid_cgm = bool(cgm_ok and pd.notna(t_val) and not is_dup)

    out["interval_status"] = interval_status
    out["segment_id"] = segment_ids
    out = attach_timestamp_targets(out)

    valid_seg_count = len({s for s in segment_ids if s >= 0})
    aligned_30 = int(out["target_30m_mg_dl"].notna().sum())
    aligned_60 = int(out["target_60m_mg_dl"].notna().sum())
    both_aligned = int((out["target_30m_mg_dl"].notna() & out["target_60m_mg_dl"].notna()).sum())
    valid_anchor_candidates = int((out["segment_id"] >= 0).sum())

    stats = TimestampAlignmentStats(
        cohort=str(out["cohort"].iloc[0]) if len(out) else "",
        pseudo_patient_id=str(out["pseudo_patient_id"].iloc[0]) if len(out) else "",
        pseudo_session_id=str(out["pseudo_session_id"].iloc[0]) if len(out) else "",
        total_rows=int(len(out)),
        exact_15m_intervals=exact_cnt,
        subsecond_jitter_intervals=jitter_cnt,
        short_irregular_intervals=short_cnt,
        long_gap_intervals=gap_cnt,
        contiguous_segments=valid_seg_count,
        aligned_30m_targets=aligned_30,
        aligned_60m_targets=aligned_60,
        both_targets_aligned=both_aligned,
        rejected_30m_non_aligned=max(0, valid_anchor_candidates - aligned_30),
        rejected_60m_non_aligned=max(0, valid_anchor_candidates - aligned_60),
    )
    return out, stats


def attach_timestamp_targets(
    df: pd.DataFrame,
    horizons_minutes: tuple[int, ...] = (30, 60),
    tolerance_minutes: float = 0.5,
) -> pd.DataFrame:
    """Match forecast targets using actual timestamps within the same contiguous segment."""
    out = df.copy()
    ts_series = pd.to_datetime(out["timestamp"], format="mixed", errors="coerce")
    # Force nanosecond resolution for pandas 3.x compatibility (excel dates may be us/ms)
    ts_ns = ts_series.dt.as_unit("ns").astype("int64").to_numpy()
    cgm = out["cgm_mg_dl"].to_numpy(dtype=float)
    seg = out["segment_id"].to_numpy(dtype=int)
    n = len(out)
    tol_ns = int(tolerance_minutes * 60.0 * 1e9)

    for h in horizons_minutes:
        horizon_ns = int(h * 60.0 * 1e9)
        target_vals = np.full(n, np.nan, dtype=float)
        target_ts: list[str | None] = [None] * n
        target_status: list[str] = ["invalid_anchor"] * n

        for i in range(n):
            if seg[i] < 0 or np.isnan(cgm[i]):
                continue
            expected_ns = ts_ns[i] + horizon_ns
            # Advance search index via binary search on sorted non-NaT prefix/array
            j = i + 1
            best_j = -1
            best_diff = tol_ns + 1
            while j < n:
                if seg[j] < 0:
                    j += 1
                    continue
                if seg[j] != seg[i]:
                    break
                diff = abs(int(ts_ns[j]) - expected_ns)
                if diff <= tol_ns and diff < best_diff:
                    best_diff = diff
                    best_j = j
                if ts_ns[j] > expected_ns + tol_ns:
                    break
                j += 1

            if best_j >= 0 and not np.isnan(cgm[best_j]):
                target_vals[i] = float(cgm[best_j])
                target_ts[i] = pd.Timestamp(ts_ns[best_j]).isoformat()
                target_status[i] = "aligned"
            else:
                target_status[i] = "unaligned_or_crosses_gap"

        out[f"target_{h}m_mg_dl"] = target_vals
        out[f"target_{h}m_timestamp"] = target_ts
        out[f"target_{h}m_status"] = target_status

    return out
