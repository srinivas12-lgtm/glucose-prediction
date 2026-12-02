"""Continuous CGM series reconstruction and 4-step target builder for Chronos-2 LoRA fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


FORBIDDEN_FEATURE_KEYWORDS = (
    "meal",
    "carb",
    "insulin",
    "medication",
    "dose",
    "age",
    "gender",
    "bmi",
    "patient_id",
    "session_id",
    "hour",
    "day",
    "target_",
)


@dataclass(frozen=True)
class ContinuousSegment:
    """Single contiguous gap-free CGM series from one session segment."""

    split: str
    cohort: str
    pseudo_patient_id: str
    pseudo_session_id: str
    segment_id: int
    values: np.ndarray  # 1D float32 array of cgm_mg_dl
    n_eligible_windows: int


@dataclass(frozen=True)
class Phase4BFinetuneData:
    """Verified train/val continuous series and 20-step (16+4) validation windows."""

    train_series: list[np.ndarray]
    val_series: list[np.ndarray]
    val_windows: np.ndarray  # (N_val, 1, 20) float32 -> [0:16]=context, [16:20]=future_4step
    val_targets_30_60: np.ndarray  # (N_val, 2) float32 -> step 1 (+30m), step 3 (+60m)
    val_metadata: pd.DataFrame
    train_segments: list[ContinuousSegment]
    val_segments: list[ContinuousSegment]
    stats: dict[str, Any]


def verify_patient_disjointness(df: pd.DataFrame) -> dict[str, int]:
    """Assert zero patient overlap across train/val/test partitions."""
    if "split" not in df.columns or "pseudo_patient_id" not in df.columns:
        raise ValueError("DataFrame must include 'split' and 'pseudo_patient_id' columns")

    pseudo_overlap = int((df.groupby("pseudo_patient_id")["split"].nunique() > 1).sum())
    if pseudo_overlap > 0:
        raise ValueError(f"Cross-split pseudo_patient_id overlap detected: {pseudo_overlap}")

    base_overlap = 0
    if "patient_id" in df.columns:
        base_pt = df["patient_id"].astype(str).str.replace(r"_V\d+$", "", regex=True)
        base_overlap = int((df.groupby(base_pt)["split"].nunique() > 1).sum())
        if base_overlap > 0:
            raise ValueError(f"Cross-split base patient_id overlap detected: {base_overlap}")

    return {"pseudo_patient_overlap": pseudo_overlap, "base_patient_overlap": base_overlap}


def extract_continuous_segments(
    df: pd.DataFrame,
    split: str,
    context_length: int = 16,
    prediction_length: int = 4,
    min_past: int = 16,
    nominal_interval_minutes: float = 15.0,
    max_interval_jitter_minutes: float = 0.5,
) -> list[ContinuousSegment]:
    """Reconstruct strictly chronological, gap-free univariate CGM segments for one split."""
    if context_length < 1 or prediction_length < 1 or min_past < 1:
        raise ValueError("context_length, prediction_length, and min_past must all be >= 1")

    min_len = min_past + prediction_length
    sub = df[(df["split"] == split) & (df["segment_id"] >= 0)].copy()
    if sub.empty:
        return []

    sub["_ts"] = pd.to_datetime(sub["timestamp"], format="mixed", errors="raise")
    segments: list[ContinuousSegment] = []

    for (sess_id, seg_id), grp in sub.groupby(["pseudo_session_id", "segment_id"], sort=False):
        grp = grp.sort_values("_ts").reset_index(drop=True)
        vals = grp["cgm_mg_dl"].to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite CGM values in segment {(sess_id, seg_id)}")

        if len(vals) > 1:
            dt_min = grp["_ts"].diff().dropna().dt.total_seconds().to_numpy() / 60.0
            max_err = float(np.max(np.abs(dt_min - nominal_interval_minutes)))
            if max_err > max_interval_jitter_minutes:
                raise ValueError(
                    f"Segment {(sess_id, seg_id)} has gap/jitter {max_err:.3f}m > {max_interval_jitter_minutes}m"
                )

        if len(vals) < min_len:
            continue

        n_win = max(0, len(vals) - (context_length + prediction_length) + 1)
        segments.append(
            ContinuousSegment(
                split=split,
                cohort=str(grp["cohort"].iloc[0]),
                pseudo_patient_id=str(grp["pseudo_patient_id"].iloc[0]),
                pseudo_session_id=str(sess_id),
                segment_id=int(seg_id),
                values=np.ascontiguousarray(vals, dtype=np.float32),
                n_eligible_windows=int(n_win),
            )
        )

    return segments


def build_sliding_evaluation_windows(
    df: pd.DataFrame,
    split: str,
    context_length: int = 16,
    prediction_length: int = 4,
    nominal_interval_minutes: float = 15.0,
    max_interval_jitter_minutes: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build contiguous `(N, 1, context_length + prediction_length)` windows and metadata."""
    total_len = context_length + prediction_length
    sub = df[(df["split"] == split) & (df["segment_id"] >= 0)].copy()
    sub["_ts"] = pd.to_datetime(sub["timestamp"], format="mixed", errors="raise")

    win_chunks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    for sess_id, sess_grp in sub.groupby("pseudo_session_id", sort=False):
        for seg_id, grp in sess_grp.groupby("segment_id", sort=False):
            grp = grp.sort_values("_ts").reset_index(drop=True)
            if len(grp) < total_len:
                continue
            vals = grp["cgm_mg_dl"].to_numpy(dtype=np.float32)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Non-finite CGM values in {(sess_id, seg_id)}")
            dt_min = grp["_ts"].diff().dropna().dt.total_seconds().to_numpy() / 60.0
            if len(dt_min) > 0 and float(np.max(np.abs(dt_min - nominal_interval_minutes))) > max_interval_jitter_minutes:
                raise ValueError(f"Interval error in {(sess_id, seg_id)}")

            ts_strs = grp["timestamp"].astype(str).tolist()
            cohort = str(grp["cohort"].iloc[0])
            pid = str(grp["pseudo_patient_id"].iloc[0])

            # Slide strictly within this continuous segment (no gap crossing)
            n_win = len(vals) - total_len + 1
            idx = np.arange(n_win)[:, None] + np.arange(total_len)[None, :]
            seg_wins = vals[idx][:, None, :]  # (n_win, 1, 20)
            win_chunks.append(seg_wins)

            for k in range(n_win):
                anc_i = k + context_length - 1
                meta_rows.append(
                    {
                        "cohort": cohort,
                        "pseudo_patient_id": pid,
                        "pseudo_session_id": str(sess_id),
                        "segment_id": int(seg_id),
                        "split": split,
                        "anchor_timestamp": ts_strs[anc_i],
                        "target_30m_timestamp": ts_strs[anc_i + 2],
                        "target_60m_timestamp": ts_strs[anc_i + 4],
                    }
                )

    if not win_chunks:
        return (
            np.empty((0, 1, total_len), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            pd.DataFrame(columns=["cohort", "pseudo_patient_id", "pseudo_session_id", "segment_id", "split"]),
        )

    windows = np.concatenate(win_chunks, axis=0).astype(np.float32)
    targets_30_60 = windows[:, 0, [context_length + 1, context_length + 3]].astype(np.float32)
    meta_df = pd.DataFrame(meta_rows)
    return windows, targets_30_60, meta_df


def _summarize_segments(segments: list[ContinuousSegment]) -> dict[str, Any]:
    if not segments:
        return {"n_series": 0, "n_patients": 0, "n_sessions": 0, "n_eligible_windows": 0}
    lengths = np.array([len(s.values) for s in segments], dtype=np.int64)
    return {
        "n_series": int(len(segments)),
        "n_patients": int(len({s.pseudo_patient_id for s in segments})),
        "n_sessions": int(len({s.pseudo_session_id for s in segments})),
        "n_t1dm_patients": int(len({s.pseudo_patient_id for s in segments if s.cohort == "T1DM"})),
        "n_t2dm_patients": int(len({s.pseudo_patient_id for s in segments if s.cohort == "T2DM"})),
        "n_eligible_windows": int(sum(s.n_eligible_windows for s in segments)),
        "total_points": int(lengths.sum()),
        "length_min": int(lengths.min()),
        "length_p25": int(np.percentile(lengths, 25)),
        "length_median": int(np.median(lengths)),
        "length_p75": int(np.percentile(lengths, 75)),
        "length_max": int(lengths.max()),
    }


def prepare_phase4b_finetune_data(
    aligned_csv_path: str | Path = "data/interim/model_a_aligned.csv",
    model_a_processed_dir: str | Path | None = "data/processed/model_a_full",
    context_length: int = 16,
    prediction_length: int = 4,
    min_past: int = 16,
    nominal_interval_minutes: float = 15.0,
    max_interval_jitter_minutes: float = 0.5,
) -> Phase4BFinetuneData:
    """Build verified train/val continuous CGM series and 20-step validation windows."""
    csv_path = Path(aligned_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing aligned Model A CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    overlap_info = verify_patient_disjointness(df)

    # Double-check train/val have no test overlap
    train_pts = set(df.loc[df["split"] == "train", "pseudo_patient_id"].astype(str))
    val_pts = set(df.loc[df["split"] == "val", "pseudo_patient_id"].astype(str))
    test_pts = set(df.loc[df["split"] == "test", "pseudo_patient_id"].astype(str))
    if (train_pts & test_pts) or (val_pts & test_pts) or (train_pts & val_pts):
        raise ValueError("Train/val/test patient sets are not strictly disjoint")

    train_segments = extract_continuous_segments(
        df,
        split="train",
        context_length=context_length,
        prediction_length=prediction_length,
        min_past=min_past,
        nominal_interval_minutes=nominal_interval_minutes,
        max_interval_jitter_minutes=max_interval_jitter_minutes,
    )
    val_segments = extract_continuous_segments(
        df,
        split="val",
        context_length=context_length,
        prediction_length=prediction_length,
        min_past=min_past,
        nominal_interval_minutes=nominal_interval_minutes,
        max_interval_jitter_minutes=max_interval_jitter_minutes,
    )
    val_windows, val_targets_30_60, val_metadata = build_sliding_evaluation_windows(
        df,
        split="val",
        context_length=context_length,
        prediction_length=prediction_length,
        nominal_interval_minutes=nominal_interval_minutes,
        max_interval_jitter_minutes=max_interval_jitter_minutes,
    )

    if model_a_processed_dir is not None and Path(model_a_processed_dir).exists():
        proc_dir = Path(model_a_processed_dir)
        with np.load(proc_dir / "val.npz") as val_npz:
            expected_val_x = val_npz["X"][:, :, 0]
            expected_val_y = val_npz["y"]
        if len(val_windows) != len(expected_val_y):
            raise ValueError(
                f"Validation window count mismatch vs Phase 3 val.npz: {len(val_windows)} != {len(expected_val_y)}"
            )
        if not np.allclose(val_windows[:, 0, :context_length], expected_val_x, atol=1e-4):
            raise ValueError("Validation lookback windows do not match Phase 3 val.npz X")
        if not np.allclose(val_targets_30_60, expected_val_y, atol=1e-4):
            raise ValueError("Validation 30m/60m targets do not match Phase 3 val.npz y")

    stats = {
        "context_length": context_length,
        "prediction_length": prediction_length,
        "min_past": min_past,
        "overlap_checks": overlap_info,
        "train": _summarize_segments(train_segments),
        "val": _summarize_segments(val_segments),
        "val_windows_count": int(len(val_windows)),
        "test_patients_count": int(len(test_pts)),
    }

    return Phase4BFinetuneData(
        train_series=[s.values for s in train_segments],
        val_series=[s.values for s in val_segments],
        val_windows=val_windows,
        val_targets_30_60=val_targets_30_60,
        val_metadata=val_metadata,
        train_segments=train_segments,
        val_segments=val_segments,
        stats=stats,
    )
