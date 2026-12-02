"""Deterministic patient-level splitting with zero cross-split patient leakage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PatientSplitRecord:
    """Privacy-safe patient-level split membership record."""

    pseudo_patient_id: str
    cohort: str
    split: str
    session_count: int
    pseudo_session_ids: str
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assign_patient_splits(
    sessions_meta: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[dict[tuple[str, str], str], list[PatientSplitRecord]]:
    """Assign train/val/test splits grouped by `(cohort, patient_id)` with cohort stratification.

    Guarantees all sessions belonging to the same base patient stay in the same split
    and asserts zero patient overlap across splits.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    # Group sessions by (cohort, patient_id)
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for meta in sessions_meta:
        key = (str(meta["cohort"]), str(meta["patient_id"]))
        entry = grouped.setdefault(
            key,
            {
                "cohort": str(meta["cohort"]),
                "patient_id": str(meta["patient_id"]),
                "pseudo_patient_id": str(meta["pseudo_patient_id"]),
                "pseudo_sessions": [],
            },
        )
        entry["pseudo_sessions"].append(str(meta["pseudo_session_id"]))

    rng = np.random.default_rng(seed)
    patient_to_split: dict[tuple[str, str], str] = {}
    records: list[PatientSplitRecord] = []

    for cohort in sorted({k[0] for k in grouped}):
        cohort_keys = sorted([k for k in grouped if k[0] == cohort])
        perm = rng.permutation(len(cohort_keys))
        shuffled = [cohort_keys[int(i)] for i in perm]

        n = len(shuffled)
        if n < 3:
            raise ValueError(f"Cohort '{cohort}' has only {n} patients; cannot form train/val/test.")
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        n_train = n - n_val - n_test
        if n_train < 1:
            raise ValueError(f"Not enough patients in cohort '{cohort}' for non-empty train split.")

        split_slices = {
            "train": shuffled[:n_train],
            "val": shuffled[n_train : n_train + n_val],
            "test": shuffled[n_train + n_val :],
        }
        for split_name, keys in split_slices.items():
            for key in keys:
                patient_to_split[key] = split_name
                info = grouped[key]
                records.append(
                    PatientSplitRecord(
                        pseudo_patient_id=info["pseudo_patient_id"],
                        cohort=info["cohort"],
                        split=split_name,
                        session_count=len(info["pseudo_sessions"]),
                        pseudo_session_ids=";".join(sorted(info["pseudo_sessions"])),
                        seed=seed,
                    )
                )

    verify_zero_patient_overlap(patient_to_split)
    records.sort(key=lambda r: (r.split, r.cohort, r.pseudo_patient_id))
    return patient_to_split, records


def verify_zero_patient_overlap(patient_to_split: dict[tuple[str, str], str]) -> None:
    """Assert zero base-patient overlap across train, val, and test splits."""
    by_split: dict[str, set[tuple[str, str]]] = {"train": set(), "val": set(), "test": set()}
    for key, split in patient_to_split.items():
        by_split[split].add(key)

    if by_split["train"] & by_split["val"]:
        raise AssertionError("Patient leakage detected between train and val splits!")
    if by_split["train"] & by_split["test"]:
        raise AssertionError("Patient leakage detected between train and test splits!")
    if by_split["val"] & by_split["test"]:
        raise AssertionError("Patient leakage detected between val and test splits!")

    # Also assert base patient_id alone has zero cross-cohort collision across splits
    id_splits: dict[str, set[str]] = {}
    for (_, pid), split in patient_to_split.items():
        id_splits.setdefault(pid, set()).add(split)
    leaking_ids = [pid for pid, sp in id_splits.items() if len(sp) > 1]
    if leaking_ids:
        raise AssertionError(f"Base patient IDs span multiple splits: {leaking_ids}")


def summarize_splits(records: list[PatientSplitRecord]) -> pd.DataFrame:
    """Summarize patient and session counts by split and cohort."""
    df = pd.DataFrame([r.to_dict() for r in records])
    return (
        df.groupby(["split", "cohort"], as_index=False)
        .agg(patients=("pseudo_patient_id", "nunique"), sessions=("session_count", "sum"))
        .sort_values(["split", "cohort"])
    )
