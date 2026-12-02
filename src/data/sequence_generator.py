"""Timestamp-aware sequence generation and matched-cohort builder (Phase 3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LookbackAnalysisRow:
    """Metrics for one candidate lookback window evaluated across the dataset."""

    lookback_minutes: int
    lookback_steps: int
    total_valid_anchors: int
    valid_sequences: int
    discarded_anchors: int
    missing_window_rate_pct: float
    retained_pct: float
    eligible_sessions: int
    eligible_patients: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SequenceBundle:
    """In-memory supervised sequences `(X, y)` with traceability metadata."""

    name: str
    lookback_minutes: int
    lookback_steps: int
    feature_names: tuple[str, ...]
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame


def _valid_anchor_indices_for_session(
    sess: pd.DataFrame,
    feat_arr: np.ndarray,
    lookback_steps: int,
    nominal_interval_minutes: float,
) -> np.ndarray:
    """Return integer anchor indices in `sess` that satisfy all causal/gap/target rules."""
    n = len(sess)
    if n < lookback_steps:
        return np.empty(0, dtype=np.int64)

    seg = sess["segment_id"].to_numpy(dtype=np.int64)
    ts_ns = pd.to_datetime(sess["timestamp"], format="mixed", errors="coerce").dt.as_unit("ns").astype("int64").to_numpy()
    y30 = sess["target_30m_mg_dl"].to_numpy(dtype=float)
    y60 = sess["target_60m_mg_dl"].to_numpy(dtype=float)

    expected_span_ns = int(round((lookback_steps - 1) * nominal_interval_minutes * 60.0 * 1e9))
    span_tol_ns = int(30.0 * 1e9)

    valid_idx: list[int] = []
    # Check each contiguous non-negative segment directly
    row_has_nan = np.isnan(feat_arr).any(axis=1)
    start = 0
    while start < n:
        if seg[start] < 0:
            start += 1
            continue
        seg_val = seg[start]
        end = start
        while end < n and seg[end] == seg_val:
            end += 1

        seg_len = end - start
        if seg_len >= lookback_steps:
            # Running count of NaNs inside window of length lookback_steps
            seg_nan = row_has_nan[start:end].astype(np.int64)
            csum = np.concatenate(([0], np.cumsum(seg_nan)))
            for offset in range(lookback_steps - 1, seg_len):
                i = start + offset
                if np.isnan(y30[i]) or np.isnan(y60[i]):
                    continue
                if (csum[offset + 1] - csum[offset - lookback_steps + 1]) > 0:
                    continue
                span_ns = int(ts_ns[i] - ts_ns[i - lookback_steps + 1])
                if abs(span_ns - expected_span_ns) <= span_tol_ns:
                    valid_idx.append(i)

        start = end

    return np.asarray(valid_idx, dtype=np.int64)


def generate_sequences(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    lookback_minutes: int,
    nominal_interval_minutes: float = 15.0,
    name: str = "dataset",
) -> SequenceBundle:
    """Build strictly causal lookback sequences without crossing gaps or missing targets."""
    if lookback_minutes <= 0:
        raise ValueError("lookback_minutes must be positive")
    lookback_steps = int(round(lookback_minutes / nominal_interval_minutes))
    if lookback_steps < 1:
        raise ValueError("lookback_steps must be >= 1")

    empty_meta = pd.DataFrame(
        columns=[
            "cohort",
            "pseudo_patient_id",
            "pseudo_session_id",
            "session_id",
            "split",
            "anchor_timestamp",
            "target_30m_timestamp",
            "target_60m_timestamp",
            "target_30m_mg_dl",
            "target_60m_mg_dl",
        ]
    )
    if df.empty:
        return SequenceBundle(
            name=name,
            lookback_minutes=lookback_minutes,
            lookback_steps=lookback_steps,
            feature_names=feature_cols,
            X=np.empty((0, lookback_steps, len(feature_cols)), dtype=np.float32),
            y=np.empty((0, 2), dtype=np.float32),
            metadata=empty_meta,
        )

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    meta_chunks: list[pd.DataFrame] = []

    for _, sess_df in df.groupby("session_id", sort=False):
        sess = sess_df.reset_index(drop=True)
        feat_arr = sess[list(feature_cols)].to_numpy(dtype=np.float32)
        anchors = _valid_anchor_indices_for_session(
            sess=sess,
            feat_arr=feat_arr,
            lookback_steps=lookback_steps,
            nominal_interval_minutes=nominal_interval_minutes,
        )
        if len(anchors) == 0:
            continue

        # Vectorized window gathering via index offsets
        offsets = np.arange(-lookback_steps + 1, 1, dtype=np.int64)[None, :]
        win_indices = anchors[:, None] + offsets
        x_chunks.append(feat_arr[win_indices])

        y_chunk = np.column_stack(
            [
                sess["target_30m_mg_dl"].to_numpy(dtype=np.float32)[anchors],
                sess["target_60m_mg_dl"].to_numpy(dtype=np.float32)[anchors],
            ]
        )
        y_chunks.append(y_chunk)

        anchor_ts = pd.to_datetime(sess["timestamp"].iloc[anchors], format="mixed").dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str.rstrip("0").str.rstrip(".")
        meta_chunk = pd.DataFrame(
            {
                "cohort": sess["cohort"].iloc[anchors].astype(str).to_numpy(),
                "pseudo_patient_id": sess["pseudo_patient_id"].iloc[anchors].astype(str).to_numpy(),
                "pseudo_session_id": sess["pseudo_session_id"].iloc[anchors].astype(str).to_numpy(),
                "session_id": sess["session_id"].iloc[anchors].astype(str).to_numpy(),
                "split": sess["split"].iloc[anchors].astype(str).to_numpy(),
                "anchor_timestamp": anchor_ts.to_numpy(),
                "target_30m_timestamp": sess["target_30m_timestamp"].iloc[anchors].astype(str).to_numpy(),
                "target_60m_timestamp": sess["target_60m_timestamp"].iloc[anchors].astype(str).to_numpy(),
                "target_30m_mg_dl": y_chunk[:, 0].astype(float),
                "target_60m_mg_dl": y_chunk[:, 1].astype(float),
            }
        )
        meta_chunks.append(meta_chunk)

    if x_chunks:
        x_arr = np.concatenate(x_chunks, axis=0).astype(np.float32)
        y_arr = np.concatenate(y_chunks, axis=0).astype(np.float32)
        meta_df = pd.concat(meta_chunks, ignore_index=True)
    else:
        x_arr = np.empty((0, lookback_steps, len(feature_cols)), dtype=np.float32)
        y_arr = np.empty((0, 2), dtype=np.float32)
        meta_df = empty_meta

    return SequenceBundle(
        name=name,
        lookback_minutes=lookback_minutes,
        lookback_steps=lookback_steps,
        feature_names=feature_cols,
        X=x_arr,
        y=y_arr,
        metadata=meta_df,
    )


def analyze_lookback_candidates(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    candidate_minutes: tuple[int, ...] = (60, 120, 240, 360, 720),
    nominal_interval_minutes: float = 15.0,
) -> list[LookbackAnalysisRow]:
    """Evaluate valid sequence counts, eligible patients/sessions, and retention across lookbacks."""
    valid_anchors = int((df["segment_id"] >= 0).sum())
    results: list[LookbackAnalysisRow] = []
    for lb_min in candidate_minutes:
        bundle = generate_sequences(
            df=df,
            feature_cols=feature_cols,
            lookback_minutes=lb_min,
            nominal_interval_minutes=nominal_interval_minutes,
            name=f"candidate_{lb_min}m",
        )
        seq_cnt = int(len(bundle.X))
        discarded = max(0, valid_anchors - seq_cnt)
        miss_rate = round((discarded / valid_anchors) * 100.0, 2) if valid_anchors else 0.0
        retained = round((seq_cnt / valid_anchors) * 100.0, 2) if valid_anchors else 0.0
        elig_sessions = int(bundle.metadata["session_id"].nunique()) if seq_cnt else 0
        elig_patients = int(bundle.metadata["pseudo_patient_id"].nunique()) if seq_cnt else 0
        results.append(
            LookbackAnalysisRow(
                lookback_minutes=lb_min,
                lookback_steps=bundle.lookback_steps,
                total_valid_anchors=valid_anchors,
                valid_sequences=seq_cnt,
                discarded_anchors=discarded,
                missing_window_rate_pct=miss_rate,
                retained_pct=retained,
                eligible_sessions=elig_sessions,
                eligible_patients=elig_patients,
            )
        )
    return results


def build_matched_cohort_bundles(
    model_a_df: pd.DataFrame,
    model_b_matched_df: pd.DataFrame,
    model_a_features: tuple[str, ...],
    model_b_features: tuple[str, ...],
    lookback_minutes: int,
    nominal_interval_minutes: float = 15.0,
) -> tuple[SequenceBundle, SequenceBundle, SequenceBundle]:
    """Produce (model_a_full, model_a_matched, model_b_matched) with identical matched anchors."""
    a_full = generate_sequences(
        df=model_a_df,
        feature_cols=model_a_features,
        lookback_minutes=lookback_minutes,
        nominal_interval_minutes=nominal_interval_minutes,
        name="model_a_full",
    )

    b_matched = generate_sequences(
        df=model_b_matched_df,
        feature_cols=model_b_features,
        lookback_minutes=lookback_minutes,
        nominal_interval_minutes=nominal_interval_minutes,
        name="model_b_matched",
    )

    matched_sessions = set(model_b_matched_df["session_id"].unique())
    a_subset_df = model_a_df.loc[model_a_df["session_id"].isin(matched_sessions)].copy()
    a_matched = generate_sequences(
        df=a_subset_df,
        feature_cols=model_a_features,
        lookback_minutes=lookback_minutes,
        nominal_interval_minutes=nominal_interval_minutes,
        name="model_a_matched",
    )

    if len(a_matched.metadata) != len(b_matched.metadata) or not (
        a_matched.metadata[["session_id", "anchor_timestamp"]].equals(
            b_matched.metadata[["session_id", "anchor_timestamp"]]
        )
    ):
        a_keys = list(zip(a_matched.metadata["session_id"], a_matched.metadata["anchor_timestamp"]))
        b_keys = list(zip(b_matched.metadata["session_id"], b_matched.metadata["anchor_timestamp"]))
        common = set(a_keys) & set(b_keys)
        a_mask = [k in common for k in a_keys]
        b_mask = [k in common for k in b_keys]
        a_matched = SequenceBundle(
            name=a_matched.name,
            lookback_minutes=a_matched.lookback_minutes,
            lookback_steps=a_matched.lookback_steps,
            feature_names=a_matched.feature_names,
            X=a_matched.X[a_mask],
            y=a_matched.y[a_mask],
            metadata=a_matched.metadata.loc[a_mask].reset_index(drop=True),
        )
        b_matched = SequenceBundle(
            name=b_matched.name,
            lookback_minutes=b_matched.lookback_minutes,
            lookback_steps=b_matched.lookback_steps,
            feature_names=b_matched.feature_names,
            X=b_matched.X[b_mask],
            y=b_matched.y[b_mask],
            metadata=b_matched.metadata.loc[b_mask].reset_index(drop=True),
        )

    assert len(a_matched.X) == len(b_matched.X), "Matched cohorts must have identical sequence count"
    if len(a_matched.metadata):
        assert a_matched.metadata[["pseudo_patient_id", "session_id", "anchor_timestamp", "split"]].equals(
            b_matched.metadata[["pseudo_patient_id", "session_id", "anchor_timestamp", "split"]]
        ), "Matched cohorts must align on patient, session, anchor timestamp, and split"
        assert np.allclose(a_matched.y, b_matched.y), "Matched cohorts must have identical targets"

    return a_full, a_matched, b_matched
