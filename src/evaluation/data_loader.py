"""Verified data loading and integrity assertions for Phase 4A Model A evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.sequence_generator import generate_sequences


@dataclass(frozen=True)
class LoadedSplit:
    """Verified Model A univariate CGM evaluation split."""

    dataset_name: str
    split: str
    lookback_steps: int
    lookback_minutes: int
    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame
    integrity: dict[str, Any]


def _verify_arrays(X: np.ndarray, y: np.ndarray, expected_steps: int | None = None) -> None:
    if X.ndim != 3 or X.shape[2] != 1:
        raise ValueError(f"Model A requires X shape (N, L, 1), got {X.shape}")
    if expected_steps is not None and X.shape[1] != expected_steps:
        raise ValueError(f"Expected lookback_steps={expected_steps}, got {X.shape[1]}")
    if y.ndim != 2 or y.shape[1] != 2:
        raise ValueError(f"Expected y shape (N, 2), got {y.shape}")
    if X.shape[0] != y.shape[0] or X.shape[0] == 0:
        raise ValueError(f"Invalid sample counts: X={X.shape}, y={y.shape}")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("Non-finite values detected in X or y")


def load_model_a_processed_split(
    processed_dir: str | Path = "data/processed/model_a_full",
    split: str = "test",
    expected_steps: int = 16,
    nominal_interval_minutes: float = 15.0,
) -> LoadedSplit:
    """Load a prebuilt Model A split (`test.npz` + `metadata.csv`) and verify integrity."""
    root = Path(processed_dir)
    npz_path = root / f"{split}.npz"
    meta_path = root / "metadata.csv"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing processed split archive: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    with np.load(npz_path) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)
    _verify_arrays(X, y, expected_steps=expected_steps)

    full_meta = pd.read_csv(meta_path)
    if "pseudo_patient_id" in full_meta.columns and "split" in full_meta.columns:
        patient_split_counts = full_meta.groupby("pseudo_patient_id")["split"].nunique()
        overlap_count = int((patient_split_counts > 1).sum())
        if overlap_count > 0:
            raise ValueError(f"Patient overlap across splits detected: {overlap_count}")
    else:
        overlap_count = -1

    split_meta = full_meta[full_meta["split"] == split].reset_index(drop=True)
    if len(split_meta) != len(y):
        raise ValueError(
            f"Metadata row count ({len(split_meta)}) != npz sample count ({len(y)}) for split={split}"
        )

    diff_30 = float(np.max(np.abs(y[:, 0] - split_meta["target_30m_mg_dl"].to_numpy(dtype=np.float32))))
    diff_60 = float(np.max(np.abs(y[:, 1] - split_meta["target_60m_mg_dl"].to_numpy(dtype=np.float32))))
    if diff_30 > 1e-4 or diff_60 > 1e-4:
        raise ValueError(f"Target alignment mismatch between npz and metadata: diff30={diff_30}, diff60={diff_60}")

    t_anc = pd.to_datetime(split_meta["anchor_timestamp"], format="mixed")
    t_30 = pd.to_datetime(split_meta["target_30m_timestamp"], format="mixed")
    t_60 = pd.to_datetime(split_meta["target_60m_timestamp"], format="mixed")
    d30_min = (t_30 - t_anc).dt.total_seconds() / 60.0
    d60_min = (t_60 - t_anc).dt.total_seconds() / 60.0

    integrity = {
        "n_samples": int(len(y)),
        "lookback_steps": int(X.shape[1]),
        "n_features": int(X.shape[2]),
        "n_patients": int(split_meta["pseudo_patient_id"].nunique()),
        "n_sessions": int(split_meta["pseudo_session_id"].nunique()),
        "cohort_counts": {str(k): int(v) for k, v in split_meta["cohort"].value_counts().items()},
        "patient_split_overlap": overlap_count,
        "target_30m_max_abs_diff": diff_30,
        "target_60m_max_abs_diff": diff_60,
        "target_30m_delta_min_minutes": float(d30_min.min()),
        "target_30m_delta_max_minutes": float(d30_min.max()),
        "target_60m_delta_min_minutes": float(d60_min.min()),
        "target_60m_delta_max_minutes": float(d60_min.max()),
        "x_min_mg_dl": float(X.min()),
        "x_max_mg_dl": float(X.max()),
        "y_min_mg_dl": float(y.min()),
        "y_max_mg_dl": float(y.max()),
        "x_nan_count": int(np.isnan(X).sum()),
        "y_nan_count": int(np.isnan(y).sum()),
    }

    return LoadedSplit(
        dataset_name=root.name,
        split=split,
        lookback_steps=int(X.shape[1]),
        lookback_minutes=int(round(X.shape[1] * nominal_interval_minutes)),
        X=X,
        y=y,
        metadata=split_meta,
        integrity=integrity,
    )


def build_context_length_test_split(
    aligned_csv_path: str | Path = "data/interim/model_a_aligned.csv",
    lookback_steps: int = 32,
    nominal_interval_minutes: float = 15.0,
    split: str = "test",
) -> LoadedSplit:
    """Build a test split for an alternative lookback length using Phase 3 sequence rules."""
    csv_path = Path(aligned_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing aligned Model A dataset: {csv_path}")

    df = pd.read_csv(csv_path)
    if "patient_id" in df.columns:
        base_pt = df["patient_id"].astype(str).str.replace(r"_V\d+$", "", regex=True)
        overlap_count = int((df.groupby(base_pt)["split"].nunique() > 1).sum())
    else:
        overlap_count = int((df.groupby("pseudo_patient_id")["split"].nunique() > 1).sum())
    if overlap_count > 0:
        raise ValueError(f"Base patient overlap across splits detected in aligned dataset: {overlap_count}")

    split_df = df[df["split"] == split].copy()
    lookback_minutes = int(round(lookback_steps * nominal_interval_minutes))
    bundle = generate_sequences(
        split_df,
        feature_cols=("cgm_mg_dl",),
        lookback_minutes=lookback_minutes,
        nominal_interval_minutes=nominal_interval_minutes,
        name=f"model_a_{split}_L{lookback_steps}",
    )
    _verify_arrays(bundle.X, bundle.y, expected_steps=lookback_steps)
    meta = bundle.metadata.drop(columns=["session_id"], errors="ignore").reset_index(drop=True)

    integrity = {
        "n_samples": int(len(bundle.y)),
        "lookback_steps": int(bundle.X.shape[1]),
        "n_features": int(bundle.X.shape[2]),
        "n_patients": int(meta["pseudo_patient_id"].nunique()),
        "n_sessions": int(meta["pseudo_session_id"].nunique()),
        "cohort_counts": {str(k): int(v) for k, v in meta["cohort"].value_counts().items()},
        "patient_split_overlap": overlap_count,
    }
    return LoadedSplit(
        dataset_name=bundle.name,
        split=split,
        lookback_steps=lookback_steps,
        lookback_minutes=lookback_minutes,
        X=bundle.X.astype(np.float32),
        y=bundle.y.astype(np.float32),
        metadata=meta,
        integrity=integrity,
    )
