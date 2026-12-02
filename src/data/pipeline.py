"""End-to-end Phase 3 preprocessing, splitting, feature building, and sequence pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.adapters import LoadedSession, ShanghaiT1DMAdapter, ShanghaiT2DMAdapter
from src.data.cleaning import CleaningAuditEntry, clean_session
from src.data.features import MODEL_A_FEATURES, MODEL_B_FEATURES, build_model_a_dataset, build_model_b_dataset
from src.data.insulin_parser import parse_session_insulin
from src.data.meal_parser import parse_session_meals
from src.data.medication_parser import parse_session_medications
from src.data.schema import InsulinEvent, MealEvent, MedicationEvent, SchemaMappingRecord
from src.data.sequence_generator import (
    LookbackAnalysisRow,
    SequenceBundle,
    analyze_lookback_candidates,
    build_matched_cohort_bundles,
)
from src.data.splitting import PatientSplitRecord, assign_patient_splits, summarize_splits
from src.data.timestamps import TimestampAlignmentStats, align_session_timestamps
from src.data.validation import SessionValidationReport, validate_session


def run_preprocessing(
    raw_dir: Path = Path("data/raw"),
    interim_dir: Path = Path("data/interim"),
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, Any]:
    """Load, validate, clean, parse, align, split, and save interim Phase 3 artifacts."""
    interim_dir.mkdir(parents=True, exist_ok=True)

    t1_adapter = ShanghaiT1DMAdapter(raw_dir / "Shanghai_T1DM")
    t2_adapter = ShanghaiT2DMAdapter(raw_dir / "Shanghai_T2DM")
    sessions: list[LoadedSession] = t1_adapter.load_all() + t2_adapter.load_all()

    schema_records: list[SchemaMappingRecord] = []
    validation_reports: list[SessionValidationReport] = []
    cleaning_audits: list[CleaningAuditEntry] = []
    meal_events: list[MealEvent] = []
    insulin_events: list[InsulinEvent] = []
    med_events: list[MedicationEvent] = []
    ts_stats: list[TimestampAlignmentStats] = []
    processed_sessions: list[pd.DataFrame] = []
    sessions_meta: list[dict[str, Any]] = []

    for sess in sessions:
        schema_records.extend(sess.schema_mappings)
        validation_reports.append(validate_session(sess))

        cleaned_df, audit_entries = clean_session(sess)
        cleaning_audits.extend(audit_entries)

        meal_df, m_events = parse_session_meals(cleaned_df)
        meal_events.extend(m_events)

        ins_df, i_events = parse_session_insulin(meal_df)
        insulin_events.extend(i_events)

        med_df, o_events = parse_session_medications(ins_df)
        med_events.extend(o_events)

        aligned_df, t_stat = align_session_timestamps(med_df)
        ts_stats.append(t_stat)

        processed_sessions.append(aligned_df)
        sessions_meta.append(
            {
                "cohort": sess.cohort,
                "patient_id": sess.patient_id,
                "pseudo_patient_id": sess.pseudo_patient_id,
                "session_id": sess.session_id,
                "pseudo_session_id": sess.pseudo_session_id,
                "sheet_matches_filename": sess.sheet_matches_filename,
                "zh_header_variant": sess.zh_header_variant,
                "unit_status": sess.unit_status,
            }
        )

    patient_to_split, split_records = assign_patient_splits(
        sessions_meta=sessions_meta,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    for df in processed_sessions:
        key = (str(df["cohort"].iloc[0]), str(df["patient_id"].iloc[0]))
        df["split"] = patient_to_split[key]

    model_a_df = build_model_a_dataset(processed_sessions)
    model_b_full_df = build_model_b_dataset(processed_sessions, require_insulin_log=False)
    model_b_matched_df = build_model_b_dataset(processed_sessions, require_insulin_log=True)

    # Save interim artifacts (gitignored under data/interim/)
    schema_df = pd.DataFrame([r.to_dict() for r in schema_records])
    val_df = pd.DataFrame([r.to_dict() for r in validation_reports])
    audit_df = pd.DataFrame([a.to_dict() for a in cleaning_audits])
    meal_df_all = pd.DataFrame([m.to_dict() for m in meal_events])
    ins_df_all = pd.DataFrame([i.to_dict() for i in insulin_events])
    med_df_all = pd.DataFrame([o.to_dict() for o in med_events])
    ts_df = pd.DataFrame([t.to_dict() for t in ts_stats])
    split_df = pd.DataFrame([s.to_dict() for s in split_records])

    schema_df.to_csv(interim_dir / "schema_mappings.csv", index=False)
    val_df.to_csv(interim_dir / "validation_before_cleaning.csv", index=False)
    audit_df.to_csv(interim_dir / "cleaning_audit_log.csv", index=False)
    meal_df_all.to_csv(interim_dir / "meal_events.csv", index=False)
    ins_df_all.to_csv(interim_dir / "insulin_events.csv", index=False)
    med_df_all.to_csv(interim_dir / "medication_events.csv", index=False)
    ts_df.to_csv(interim_dir / "timestamp_alignment_stats.csv", index=False)
    split_df.to_csv(interim_dir / "patient_splits.csv", index=False)

    model_a_df.to_csv(interim_dir / "model_a_aligned.csv", index=False)
    model_b_full_df.to_csv(interim_dir / "model_b_full_aligned.csv", index=False)
    model_b_matched_df.to_csv(interim_dir / "model_b_matched_aligned.csv", index=False)

    summary = {
        "sessions_loaded": len(sessions),
        "t1dm_sessions": sum(1 for s in sessions if s.cohort == "T1DM"),
        "t2dm_sessions": sum(1 for s in sessions if s.cohort == "T2DM"),
        "unique_patients": len(patient_to_split),
        "total_rows": int(sum(len(df) for df in processed_sessions)),
        "model_a_rows": int(len(model_a_df)),
        "model_b_full_rows": int(len(model_b_full_df)),
        "model_b_matched_rows": int(len(model_b_matched_df)),
        "model_b_matched_sessions": int(model_b_matched_df["session_id"].nunique()),
        "model_b_matched_patients": int(model_b_matched_df["pseudo_patient_id"].nunique()),
        "split_summary": summarize_splits(split_records).to_dict(orient="records"),
    }
    (interim_dir / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def save_sequence_bundle(bundle: SequenceBundle, out_dir: Path) -> dict[str, Any]:
    """Persist sequence arrays and privacy-safe metadata under `data/processed/`."""
    bundle_dir = out_dir / bundle.name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Save per-split NPZ archives plus combined NPZ
    splits_summary: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        mask = (bundle.metadata["split"] == split_name).to_numpy() if len(bundle.metadata) else np.array([], dtype=bool)
        x_sp = bundle.X[mask] if len(bundle.X) else bundle.X
        y_sp = bundle.y[mask] if len(bundle.y) else bundle.y
        np.savez_compressed(bundle_dir / f"{split_name}.npz", X=x_sp, y=y_sp)
        splits_summary[split_name] = int(len(x_sp))

    # Save privacy-safe metadata (without raw patient/session IDs)
    safe_cols = [
        "cohort",
        "pseudo_patient_id",
        "pseudo_session_id",
        "split",
        "anchor_timestamp",
        "target_30m_timestamp",
        "target_60m_timestamp",
        "target_30m_mg_dl",
        "target_60m_mg_dl",
    ]
    bundle.metadata[safe_cols].to_csv(bundle_dir / "metadata.csv", index=False)

    manifest = {
        "name": bundle.name,
        "lookback_minutes": bundle.lookback_minutes,
        "lookback_steps": bundle.lookback_steps,
        "feature_names": list(bundle.feature_names),
        "X_shape": list(bundle.X.shape),
        "y_shape": list(bundle.y.shape),
        "splits": splits_summary,
        "eligible_sessions": int(bundle.metadata["pseudo_session_id"].nunique()) if len(bundle.metadata) else 0,
        "eligible_patients": int(bundle.metadata["pseudo_patient_id"].nunique()) if len(bundle.metadata) else 0,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_sequence_generation(
    interim_dir: Path = Path("data/interim"),
    processed_dir: Path = Path("data/processed"),
    lookback_minutes: int = 240,
    candidate_lookbacks: tuple[int, ...] = (60, 120, 240, 360, 720),
    nominal_interval_minutes: float = 15.0,
) -> dict[str, Any]:
    """Analyze lookback candidates and build Model A full, Model A matched, and Model B matched."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    model_a_df = pd.read_csv(interim_dir / "model_a_aligned.csv")
    model_b_matched_df = pd.read_csv(interim_dir / "model_b_matched_aligned.csv")

    lookback_full = analyze_lookback_candidates(
        df=model_a_df,
        feature_cols=MODEL_A_FEATURES,
        candidate_minutes=candidate_lookbacks,
        nominal_interval_minutes=nominal_interval_minutes,
    )
    lookback_matched = analyze_lookback_candidates(
        df=model_b_matched_df,
        feature_cols=MODEL_B_FEATURES,
        candidate_minutes=candidate_lookbacks,
        nominal_interval_minutes=nominal_interval_minutes,
    )

    a_full, a_matched, b_matched = build_matched_cohort_bundles(
        model_a_df=model_a_df,
        model_b_matched_df=model_b_matched_df,
        model_a_features=MODEL_A_FEATURES,
        model_b_features=MODEL_B_FEATURES,
        lookback_minutes=lookback_minutes,
        nominal_interval_minutes=nominal_interval_minutes,
    )

    manifests = {
        "model_a_full": save_sequence_bundle(a_full, processed_dir),
        "model_a_matched": save_sequence_bundle(a_matched, processed_dir),
        "model_b_matched": save_sequence_bundle(b_matched, processed_dir),
        "lookback_analysis_full": [asdict(r) for r in lookback_full],
        "lookback_analysis_matched": [asdict(r) for r in lookback_matched],
    }
    (processed_dir / "sequence_generation_summary.json").write_text(
        json.dumps(manifests, indent=2), encoding="utf-8"
    )
    return manifests
