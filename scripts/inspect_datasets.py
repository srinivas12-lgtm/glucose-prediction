"""Read-only dataset inspection and feasibility reporting for GlucoPredict AI (Phase 2).

Inspects ShanghaiT1DM and ShanghaiT2DM raw time-series files and summary Excel
workbooks, producing privacy-safe CSV reports and exploratory visualizations
without modifying source data or performing preprocessing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SUPPORTED_TABULAR_EXTENSIONS = {".csv", ".xls", ".xlsx", ".txt", ".json", ".parquet"}

DIET_PLACEHOLDERS = {
    "data not available",
    "not available",
    "/",
    "-",
    "na",
    "n/a",
    "none",
    "未记录",
}


@dataclass(frozen=True)
class ParsedPatientFilename:
    """Parsed identifiers from a `<base_id>_<visit_index>_<YYYYMMDD>` stem."""

    raw_id: str
    base_id: str
    visit_index: str
    date_tag: str


def parse_patient_identifier(stem: str) -> ParsedPatientFilename:
    """Parse a patient/session stem such as `1002_1_20210521` without hardcoding IDs."""
    parts = stem.strip().split("_")
    base_id = parts[0] if len(parts) >= 1 and parts[0] else stem.strip()
    visit_index = parts[1] if len(parts) >= 2 else "0"
    date_tag = parts[2] if len(parts) >= 3 else ""
    return ParsedPatientFilename(
        raw_id=stem.strip(),
        base_id=base_id,
        visit_index=visit_index,
        date_tag=date_tag,
    )


def hash_identifier(raw_id: str, length: int = 12) -> str:
    """Return a deterministic pseudonymous SHA-256 hex prefix for an identifier."""
    return hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:length]


def normalize_column_name(col: Any) -> str:
    """Map observed header spelling/language variants to canonical inspection labels."""
    text = str(col).strip()
    if text.startswith("CGM"):
        return "cgm"
    if text.startswith("CBG"):
        return "cbg"
    if text.startswith("Blood Ketone"):
        return "blood_ketone"
    if text == "Date":
        return "timestamp"
    if text == "Dietary intake":
        return "dietary_intake"
    if text in {"饮食", "进食量"}:
        return "dietary_intake_zh"
    if text == "Insulin dose - s.c.":
        return "insulin_sc"
    if text == "Non-insulin hypoglycemic agents":
        return "non_insulin_agents"
    if text.startswith("CSII - bolus insulin"):
        return "csii_bolus"
    if text.startswith("CSII - basal insulin") or text.startswith("胰岛素泵基础量"):
        return "csii_basal"
    if text == "Insulin dose - i.v.":
        return "insulin_iv"
    return text


def discover_raw_files(raw_dir: Path) -> list[tuple[str, Path]]:
    """Discover all files inside the raw data directory with cohort/category labels."""
    discovered: list[tuple[str, Path]] = []
    if not raw_dir.exists():
        return discovered

    for entry in sorted(raw_dir.iterdir()):
        if entry.is_file():
            name_lower = entry.name.lower()
            if "t1dm" in name_lower:
                category = "T1DM"
            elif "t2dm" in name_lower:
                category = "T2DM"
            else:
                category = "ROOT"
            discovered.append((category, entry))
        elif entry.is_dir():
            if entry.name == "__MACOSX":
                continue
            category = "T1DM" if "t1dm" in entry.name.lower() else (
                "T2DM" if "t2dm" in entry.name.lower() else entry.name
            )
            for child in sorted(entry.rglob("*")):
                if child.is_file() and "__MACOSX" not in child.parts:
                    discovered.append((category, child))
    return discovered


def read_tabular_file(path: Path) -> tuple[pd.DataFrame | None, list[str], str | None]:
    """Read a supported tabular file safely without modifying the source."""
    ext = path.suffix.lower()
    if path.name.startswith("._") or path.name == ".DS_Store":
        return None, [], "macOS metadata file"
    if ext not in SUPPORTED_TABULAR_EXTENSIONS:
        return None, [], f"Unsupported extension: {ext or 'none'}"

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ext in {".xls", ".xlsx"}:
                excel = pd.ExcelFile(path)
                sheets = list(excel.sheet_names)
                df = pd.read_excel(path, sheet_name=sheets[0]) if sheets else pd.DataFrame()
                return df, sheets, None
            if ext == ".csv":
                return pd.read_csv(path), [], None
            if ext == ".txt":
                return pd.read_csv(path, sep=None, engine="python"), [], None
            if ext == ".json":
                return pd.read_json(path), [], None
            if ext == ".parquet":
                return pd.read_parquet(path), [], None
    except Exception as exc:  # pragma: no cover - defensive read error handling
        return None, [], f"{type(exc).__name__}: {exc}"
    return None, [], "Unhandled format"


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse a raw timestamp series into pandas datetime with NaT on invalid values."""
    return pd.to_datetime(series, errors="coerce")


def calculate_sampling_stats(timestamps: pd.Series) -> dict[str, Any]:
    """Calculate sampling interval statistics (in minutes) from a datetime series."""
    invalid_count = int(timestamps.isna().sum())
    valid = timestamps.dropna()
    duplicate_count = int(valid.duplicated().sum())
    ordered = valid.sort_values()

    if len(ordered) < 2:
        return {
            "valid_timestamps": int(len(valid)),
            "invalid_timestamps": invalid_count,
            "duplicate_timestamps": duplicate_count,
            "duration_hours": 0.0,
            "interval_min_minutes": None,
            "interval_max_minutes": None,
            "interval_mean_minutes": None,
            "interval_median_minutes": None,
            "interval_mode_minutes": None,
            "exact_mode_interval_count": 0,
            "subsecond_jitter_count": 0,
            "non_mode_interval_count": 0,
            "gap_count_gt_mode": 0,
            "diffs_minutes": np.array([], dtype=float),
        }

    diffs_min = ordered.diff().dropna().dt.total_seconds().to_numpy(dtype=float) / 60.0
    rounded_diffs = pd.Series(np.round(diffs_min, 3))
    mode_val = float(rounded_diffs.mode().iloc[0])
    abs_err = np.abs(diffs_min - mode_val)
    exact_mode_count = int((abs_err < 1e-6).sum())
    jitter_count = int(((abs_err >= 1e-6) & (abs_err <= 0.05)).sum())
    non_mode = int((abs_err > 0.05).sum())
    gap_gt_mode = int((diffs_min > mode_val + 0.05).sum())
    duration_hours = float((ordered.iloc[-1] - ordered.iloc[0]).total_seconds() / 3600.0)

    return {
        "valid_timestamps": int(len(valid)),
        "invalid_timestamps": invalid_count,
        "duplicate_timestamps": duplicate_count,
        "duration_hours": round(duration_hours, 2),
        "interval_min_minutes": round(float(np.min(diffs_min)), 3),
        "interval_max_minutes": round(float(np.max(diffs_min)), 3),
        "interval_mean_minutes": round(float(np.mean(diffs_min)), 3),
        "interval_median_minutes": round(float(np.median(diffs_min)), 3),
        "interval_mode_minutes": round(mode_val, 3),
        "exact_mode_interval_count": exact_mode_count,
        "subsecond_jitter_count": jitter_count,
        "non_mode_interval_count": non_mode,
        "gap_count_gt_mode": gap_gt_mode,
        "diffs_minutes": diffs_min,
    }


def detect_missing_values(df: pd.DataFrame, slash_as_missing: bool = True) -> dict[str, int]:
    """Count missing values including NaN/None and optional `/` markers."""
    counts: dict[str, int] = {}
    for col in df.columns:
        s = df[col]
        na_count = int(s.isna().sum())
        if slash_as_missing:
            non_na = s.dropna().astype(str).str.strip()
            slash_count = int((non_na == "/").sum())
            counts[str(col)] = na_count + slash_count
        else:
            counts[str(col)] = na_count
    return counts


def classify_file_content(rel_path: str, df: pd.DataFrame | None, read_note: str | None) -> tuple[str, bool, bool]:
    """Classify a file as patient_timeseries, summary_clinical, metadata, or unreadable."""
    if df is None:
        return ("metadata" if read_note == "macOS metadata file" else "unreadable"), False, False

    norm_cols = {normalize_column_name(c) for c in df.columns}
    has_ts = "timestamp" in norm_cols
    has_glucose = ("cgm" in norm_cols) or any("glucose" in str(c).lower() for c in df.columns)
    if "summary" in rel_path.lower():
        return "summary_clinical", has_ts, has_glucose
    if has_ts and "cgm" in norm_cols:
        return "patient_timeseries", True, True
    return "other_tabular", has_ts, has_glucose


def count_real_and_placeholder_meals(series: pd.Series) -> tuple[int, int]:
    """Separate real meal entries from placeholder strings such as `data not available`."""
    non_null = series.dropna().astype(str).str.strip()
    if non_null.empty:
        return 0, 0
    is_placeholder = non_null.str.lower().isin(DIET_PLACEHOLDERS)
    placeholder_count = int(is_placeholder.sum())
    real_count = int((~is_placeholder).sum())
    return real_count, placeholder_count


def count_numeric_and_nonnumeric(series: pd.Series) -> tuple[int, int, int]:
    """Count positive numeric, explicitly zero, and non-numeric non-null cells."""
    non_null = series.dropna()
    if non_null.empty:
        return 0, 0, 0
    numeric = pd.to_numeric(non_null, errors="coerce")
    non_num = int(numeric.isna().sum())
    valid_num = numeric.dropna()
    pos_count = int((valid_num > 0).sum())
    zero_count = int((valid_num == 0).sum())
    return pos_count, zero_count, non_num


def build_pseudonym_lookup(raw_ids: list[str], cohort: str) -> dict[str, tuple[str, str]]:
    """Create deterministic pseudonymous patient and session IDs sorted by raw ID."""
    parsed = sorted((parse_patient_identifier(rid) for rid in raw_ids), key=lambda p: (p.base_id, p.visit_index, p.raw_id))
    base_to_pseudo: dict[str, str] = {}
    prefix = "T1" if cohort == "T1DM" else "T2"
    pad = 2 if cohort == "T1DM" else 3
    lookup: dict[str, tuple[str, str]] = {}
    for item in parsed:
        if item.base_id not in base_to_pseudo:
            idx = len(base_to_pseudo) + 1
            base_to_pseudo[item.base_id] = f"{prefix}_P{idx:0{pad}d}"
        pseudo_patient = base_to_pseudo[item.base_id]
        pseudo_session = f"{pseudo_patient}_V{item.visit_index}"
        lookup[item.raw_id] = (pseudo_patient, pseudo_session)
    return lookup


def inspect_summary_workbook(path: Path) -> dict[str, Any]:
    """Inspect a summary Excel workbook (T1DM or T2DM)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        excel = pd.ExcelFile(path)
        sheet = excel.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet)

    missing_with_slash = detect_missing_values(df, slash_as_missing=True)
    pnums = df["Patient Number"].astype(str).str.strip().tolist() if "Patient Number" in df.columns else []
    base_ids = [parse_patient_identifier(x).base_id for x in pnums]
    return {
        "filename": path.name,
        "sheet": sheet,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "distinct_patient_numbers": len(set(pnums)),
        "distinct_base_ids": len(set(base_ids)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_with_slash": missing_with_slash,
        "patient_numbers": set(pnums),
    }


def generate_visualizations(
    viz_dir: Path,
    quality_df: pd.DataFrame,
    all_cgm_by_cohort: dict[str, list[float]],
    all_diffs_by_cohort: dict[str, list[float]],
    sample_traces: list[tuple[str, pd.DataFrame]],
    summary_stats: dict[str, dict[str, Any]],
) -> list[Path]:
    """Generate privacy-safe exploratory charts under `reports/phase_2/visualizations/`."""
    viz_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Sampling interval distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t1_diffs = np.array(all_diffs_by_cohort.get("T1DM", []))
    t2_diffs = np.array(all_diffs_by_cohort.get("T2DM", []))
    labels = ["15 min (±0.1 min)", ">15 to 30 min", ">30 to 60 min", ">60 min"]
    def bucket_counts(arr: np.ndarray) -> list[int]:
        if len(arr) == 0:
            return [0, 0, 0, 0]
        b1 = int(np.sum(np.abs(arr - 15.0) <= 0.1))
        b2 = int(np.sum((arr > 15.1) & (arr <= 30.1)))
        b3 = int(np.sum((arr > 30.1) & (arr <= 60.1)))
        b4 = int(np.sum(arr > 60.1))
        return [b1, b2, b3, b4]
    x = np.arange(len(labels))
    w = 0.35
    b_t1 = bucket_counts(t1_diffs)
    b_t2 = bucket_counts(t2_diffs)
    ax.bar(x - w / 2, b_t1, w, label=f"T1DM (n={len(t1_diffs):,})", color="#3b82f6")
    ax.bar(x + w / 2, b_t2, w, label=f"T2DM (n={len(t2_diffs):,})", color="#10b981")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Consecutive Interval Count (log scale)")
    ax.set_title("CGM Consecutive Sampling Interval Distribution (Actual Data)")
    ax.legend()
    for rect in list(ax.patches):
        h = rect.get_height()
        if h > 0:
            ax.annotate(f"{int(h):,}", (rect.get_x() + rect.get_width() / 2, h), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p1 = viz_dir / "01_sampling_interval_distribution.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Recording duration distribution (T1DM vs T2DM)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    d1 = quality_df.loc[quality_df["cohort"] == "T1DM", "duration_hours"].dropna() / 24.0
    d2 = quality_df.loc[quality_df["cohort"] == "T2DM", "duration_hours"].dropna() / 24.0
    bins = np.linspace(0, 15, 16)
    ax.hist(d2, bins=bins, alpha=0.65, label=f"T2DM (n={len(d2)} sessions)", color="#10b981", edgecolor="white")
    ax.hist(d1, bins=bins, alpha=0.8, label=f"T1DM (n={len(d1)} sessions)", color="#3b82f6", edgecolor="white")
    ax.set_xlabel("Session Recording Duration (Days)")
    ax.set_ylabel("Number of Sessions")
    ax.set_title("CGM Recording Duration Distribution by Cohort")
    ax.legend()
    fig.tight_layout()
    p2 = viz_dir / "02_recording_duration_distribution.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. CGM glucose distribution T1DM vs T2DM
    fig, ax = plt.subplots(figsize=(8, 4.5))
    c1 = np.array(all_cgm_by_cohort.get("T1DM", []))
    c2 = np.array(all_cgm_by_cohort.get("T2DM", []))
    bins_g = np.linspace(30, 480, 46)
    ax.hist(c2, bins=bins_g, density=True, alpha=0.55, label=f"T2DM (n={len(c2):,})", color="#10b981")
    ax.hist(c1, bins=bins_g, density=True, alpha=0.55, label=f"T1DM (n={len(c1):,})", color="#3b82f6")
    ax.axvline(70, color="#ef4444", linestyle="--", linewidth=1.2, label="70 mg/dL (Hypo threshold)")
    ax.axvline(180, color="#f59e0b", linestyle="--", linewidth=1.2, label="180 mg/dL (Hyper threshold)")
    ax.set_xlabel("CGM Glucose (mg/dL)")
    ax.set_ylabel("Density")
    ax.set_title("CGM Glucose Value Distribution: T1DM vs T2DM")
    ax.legend()
    fig.tight_layout()
    p3 = viz_dir / "03_cgm_distribution_t1dm_vs_t2dm.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # 4. Session-level feature availability
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cov_cols = [
        ("has_cgm", "CGM"),
        ("has_real_meal", "Dietary (Real)"),
        ("has_any_insulin", "Any Insulin"),
        ("has_insulin_sc", "Insulin s.c."),
        ("has_csii_bolus", "CSII Bolus"),
        ("has_csii_basal", "CSII Basal"),
        ("has_non_insulin_agents", "Oral Agents"),
        ("has_cbg", "CBG"),
        ("has_blood_ketone", "Ketone"),
    ]
    x2 = np.arange(len(cov_cols))
    t1_pct = [quality_df.loc[quality_df["cohort"] == "T1DM", c].mean() * 100 for c, _ in cov_cols]
    t2_pct = [quality_df.loc[quality_df["cohort"] == "T2DM", c].mean() * 100 for c, _ in cov_cols]
    ax.bar(x2 - 0.18, t1_pct, 0.36, label="T1DM (16 sessions)", color="#3b82f6")
    ax.bar(x2 + 0.18, t2_pct, 0.36, label="T2DM (109 sessions)", color="#10b981")
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in cov_cols], rotation=25, ha="right")
    ax.set_ylabel("Sessions with >= 1 Non-Placeholder Record (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Session-Level Variable Availability Across Cohorts")
    ax.legend()
    fig.tight_layout()
    p4 = viz_dir / "04_patient_data_availability.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # 5. Pseudonymous sample patient CGM traces
    if sample_traces:
        fig, axes = plt.subplots(len(sample_traces), 1, figsize=(10, 3.2 * len(sample_traces)), sharex=False)
        if len(sample_traces) == 1:
            axes = [axes]
        for ax_i, (label, trace_df) in zip(axes, sample_traces):
            ts = trace_df["timestamp"]
            cgm = trace_df["cgm"]
            hours = (ts - ts.iloc[0]).dt.total_seconds() / 3600.0
            ax_i.plot(hours, cgm, color="#2563eb", linewidth=1.1, label="CGM (mg/dL)")
            ax_i.axhspan(70, 180, color="#10b981", alpha=0.08, label="70-180 mg/dL range")
            if "meal_marker" in trace_df.columns:
                m_idx = trace_df["meal_marker"]
                if m_idx.any():
                    ax_i.scatter(hours[m_idx], cgm[m_idx], color="#f59e0b", s=18, zorder=4, label="Recorded Meal")
            ax_i.set_ylabel("CGM (mg/dL)")
            ax_i.set_title(f"Pseudonymous CGM Trace: {label}")
            ax_i.legend(loc="upper right", fontsize=8)
        axes[-1].set_xlabel("Elapsed Recording Time (Hours)")
        fig.tight_layout()
        p5 = viz_dir / "05_sample_patient_traces.png"
        fig.savefig(p5)
        plt.close(fig)
        saved.append(p5)

    # 6. Summary workbook missingness (`/` markers) top columns
    fig, ax = plt.subplots(figsize=(9, 4.8))
    t2_miss = summary_stats["T2DM"]["missing_with_slash"]
    t2_rows = summary_stats["T2DM"]["rows"]
    t1_miss = summary_stats["T1DM"]["missing_with_slash"]
    t1_rows = summary_stats["T1DM"]["rows"]
    non_zero_cols = [c for c, v in t2_miss.items() if v > 0]
    short_names = [c.split("(")[0].strip()[:28] for c in non_zero_cols]
    t2_miss_pct = [t2_miss[c] / t2_rows * 100 for c in non_zero_cols]
    # Match T1DM column ignoring case/spacing differences
    t1_lower_map = {" ".join(k.lower().split()): v for k, v in t1_miss.items()}
    t1_miss_pct = [t1_lower_map.get(" ".join(c.lower().split()), 0) / t1_rows * 100 for c in non_zero_cols]
    y = np.arange(len(non_zero_cols))
    ax.barh(y - 0.18, t1_miss_pct, 0.36, label="T1DM Summary (n=16)", color="#3b82f6")
    ax.barh(y + 0.18, t2_miss_pct, 0.36, label="T2DM Summary (n=109)", color="#10b981")
    ax.set_yticks(y)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Missing Values Marked `/` (%)")
    ax.set_title("Summary Workbook Missingness (`/` Marker) by Laboratory Field")
    ax.legend()
    fig.tight_layout()
    p6 = viz_dir / "06_summary_workbook_missingness.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6)

    return saved


def run_inspection(raw_dir: Path, reports_dir: Path) -> dict[str, Any]:
    """Run full read-only inspection and emit CSVs, visualizations, and summary metrics."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = reports_dir / "visualizations"

    # Inspect summary workbooks
    summary_stats: dict[str, dict[str, Any]] = {}
    for cohort, fname in [("T1DM", "Shanghai_T1DM_Summary.xlsx"), ("T2DM", "Shanghai_T2DM_Summary.xlsx")]:
        spath = raw_dir / fname
        if spath.exists():
            summary_stats[cohort] = inspect_summary_workbook(spath)

    discovered = discover_raw_files(raw_dir)
    inventory_rows: list[dict[str, Any]] = []
    timeseries_records: list[tuple[str, Path, pd.DataFrame, list[str]]] = []

    for cohort, fpath in discovered:
        rel_path = fpath.as_posix()
        size_bytes = int(fpath.stat().st_size)
        ext = fpath.suffix.lower() or "(none)"
        df, sheets, note = read_tabular_file(fpath)
        category, has_ts, has_glucose = classify_file_content(rel_path, df, note)

        inventory_rows.append(
            {
                "dataset_category": cohort,
                "relative_path": rel_path,
                "filename": fpath.name,
                "extension": ext,
                "size_bytes": size_bytes,
                "rows": int(df.shape[0]) if df is not None else "",
                "columns": int(df.shape[1]) if df is not None else "",
                "sheet_names": ";".join(sheets) if sheets else "",
                "content_classification": category,
                "contains_timestamps": has_ts,
                "contains_glucose": has_glucose,
                "read_status": "ok" if df is not None else (note or "error"),
            }
        )

        if category == "patient_timeseries" and df is not None:
            timeseries_records.append((cohort, fpath, df, sheets))

    inventory_df = pd.DataFrame(inventory_rows)
    inventory_csv = reports_dir / "FILE_INVENTORY.csv"
    inventory_df.to_csv(inventory_csv, index=False)

    # Build pseudonymous lookups per cohort
    cohort_raw_ids: dict[str, list[str]] = {"T1DM": [], "T2DM": []}
    for cohort, fpath, _, _ in timeseries_records:
        cohort_raw_ids.setdefault(cohort, []).append(fpath.stem)

    pseudo_lookup: dict[str, tuple[str, str]] = {}
    for cohort, rids in cohort_raw_ids.items():
        pseudo_lookup.update(build_pseudonym_lookup(rids, cohort))

    # Count visits per base ID
    base_visit_counts: dict[tuple[str, str], int] = {}
    for cohort, fpath, _, _ in timeseries_records:
        parsed = parse_patient_identifier(fpath.stem)
        key = (cohort, parsed.base_id)
        base_visit_counts[key] = base_visit_counts.get(key, 0) + 1

    mapping_rows: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    all_cgm_by_cohort: dict[str, list[float]] = {"T1DM": [], "T2DM": []}
    all_diffs_by_cohort: dict[str, list[float]] = {"T1DM": [], "T2DM": []}
    sample_traces: list[tuple[str, pd.DataFrame]] = []
    picked_t1 = False
    picked_t2_regular = False
    picked_t2_gap = False

    for cohort, fpath, raw_df, sheets in timeseries_records:
        raw_id = fpath.stem
        parsed = parse_patient_identifier(raw_id)
        pseudo_patient, pseudo_session = pseudo_lookup[raw_id]

        df = raw_df.copy()
        original_cols = [str(c) for c in df.columns]
        df.columns = [normalize_column_name(c) for c in df.columns]

        ts_parsed = parse_timestamps(df["timestamp"])
        sampling = calculate_sampling_stats(ts_parsed)
        if len(sampling["diffs_minutes"]) > 0:
            all_diffs_by_cohort.setdefault(cohort, []).extend(sampling["diffs_minutes"].tolist())

        cgm_raw = df["cgm"]
        cgm_missing = int(cgm_raw.isna().sum())
        cgm_num = pd.to_numeric(cgm_raw, errors="coerce")
        cgm_nonnumeric = int(cgm_num.isna().sum()) - cgm_missing
        valid_cgm = cgm_num.dropna()
        all_cgm_by_cohort.setdefault(cohort, []).extend(valid_cgm.tolist())

        # Covariates
        real_meals, placeholder_meals = count_real_and_placeholder_meals(df["dietary_intake"]) if "dietary_intake" in df.columns else (0, 0)
        _, placeholder_meals_zh = count_real_and_placeholder_meals(df["dietary_intake_zh"]) if "dietary_intake_zh" in df.columns else (0, 0)
        sc_count = int(df["insulin_sc"].dropna().shape[0]) if "insulin_sc" in df.columns else 0
        bolus_pos, bolus_zero, bolus_nonnum = count_numeric_and_nonnumeric(df["csii_bolus"]) if "csii_bolus" in df.columns else (0, 0, 0)
        basal_pos, basal_zero, basal_nonnum = count_numeric_and_nonnumeric(df["csii_basal"]) if "csii_basal" in df.columns else (0, 0, 0)
        bolus_num = bolus_pos + bolus_zero
        basal_num = basal_pos + basal_zero
        if "insulin_iv" in df.columns:
            iv_series = df["insulin_iv"].dropna().astype(str).str.strip()
            iv_count = int((~iv_series.str.startswith("CSII -")).sum())
            iv_stray_count = int(iv_series.str.startswith("CSII -").sum())
        else:
            iv_count, iv_stray_count = 0, 0
        oral_count = int(df["non_insulin_agents"].dropna().shape[0]) if "non_insulin_agents" in df.columns else 0
        cbg_pos, cbg_zero, _ = count_numeric_and_nonnumeric(df["cbg"]) if "cbg" in df.columns else (0, 0, 0)
        ket_pos, ket_zero, _ = count_numeric_and_nonnumeric(df["blood_ketone"]) if "blood_ketone" in df.columns else (0, 0, 0)
        cbg_num = cbg_pos + cbg_zero
        ket_num = ket_pos + ket_zero

        has_any_insulin = (sc_count + bolus_num + basal_num + iv_count) > 0
        summary_match = raw_id in summary_stats.get(cohort, {}).get("patient_numbers", set())

        ordered_ts = ts_parsed.dropna().sort_values()
        start_iso = ordered_ts.iloc[0].isoformat() if len(ordered_ts) else ""
        end_iso = ordered_ts.iloc[-1].isoformat() if len(ordered_ts) else ""

        mapping_rows.append(
            {
                "pseudo_patient_id": pseudo_patient,
                "pseudo_session_id": pseudo_session,
                "cohort": cohort,
                "visit_index": parsed.visit_index,
                "total_sessions_for_patient": base_visit_counts[(cohort, parsed.base_id)],
                "id_sha256_prefix": hash_identifier(raw_id),
                "summary_record_found": summary_match,
                "raw_timeseries_found": True,
                "id_match_status": "EXACT_MATCH" if summary_match else "UNMATCHED",
                "file_extension": fpath.suffix.lower(),
                "observations": int(len(df)),
                "duration_hours": sampling["duration_hours"],
                "recording_start": start_iso,
                "recording_end": end_iso,
            }
        )

        quality_rows.append(
            {
                "pseudo_patient_id": pseudo_patient,
                "pseudo_session_id": pseudo_session,
                "cohort": cohort,
                "rows": int(len(df)),
                "duration_hours": sampling["duration_hours"],
                "invalid_timestamps": sampling["invalid_timestamps"],
                "duplicate_timestamps": sampling["duplicate_timestamps"],
                "interval_min_min": sampling["interval_min_minutes"],
                "interval_max_min": sampling["interval_max_minutes"],
                "interval_mean_min": sampling["interval_mean_minutes"],
                "interval_median_min": sampling["interval_median_minutes"],
                "interval_mode_min": sampling["interval_mode_minutes"],
                "exact_mode_interval_count": sampling["exact_mode_interval_count"],
                "subsecond_jitter_count": sampling["subsecond_jitter_count"],
                "gap_count_gt_mode": sampling["gap_count_gt_mode"],
                "cgm_missing_rows": cgm_missing,
                "cgm_missing_pct": round(cgm_missing / len(df) * 100.0, 4) if len(df) else 0.0,
                "cgm_nonnumeric": cgm_nonnumeric,
                "cgm_min_mg_dl": round(float(valid_cgm.min()), 2) if len(valid_cgm) else None,
                "cgm_median_mg_dl": round(float(valid_cgm.median()), 2) if len(valid_cgm) else None,
                "cgm_mean_mg_dl": round(float(valid_cgm.mean()), 2) if len(valid_cgm) else None,
                "cgm_max_mg_dl": round(float(valid_cgm.max()), 2) if len(valid_cgm) else None,
                "cgm_floor_39_6_count": int((valid_cgm == 39.6).sum()),
                "cgm_lt_54_count": int((valid_cgm < 54.0).sum()),
                "cgm_lt_70_count": int((valid_cgm < 70.0).sum()),
                "cgm_gt_250_count": int((valid_cgm > 250.0).sum()),
                "cgm_gt_400_count": int((valid_cgm > 400.0).sum()),
                "has_cgm": len(valid_cgm) > 0,
                "real_meal_rows": real_meals,
                "meal_placeholder_rows": placeholder_meals,
                "meal_placeholder_zh_rows": placeholder_meals_zh,
                "has_real_meal": real_meals > 0,
                "insulin_sc_rows": sc_count,
                "has_insulin_sc": sc_count > 0,
                "csii_bolus_positive_rows": bolus_pos,
                "csii_bolus_zero_rows": bolus_zero,
                "csii_bolus_numeric_rows": bolus_num,
                "csii_bolus_nonnumeric_rows": bolus_nonnum,
                "has_csii_bolus": bolus_num > 0,
                "csii_basal_positive_rows": basal_pos,
                "csii_basal_zero_rows": basal_zero,
                "csii_basal_numeric_rows": basal_num,
                "csii_basal_nonnumeric_rows": basal_nonnum,
                "has_csii_basal": basal_num > 0,
                "insulin_iv_rows": iv_count,
                "insulin_iv_stray_rows": iv_stray_count,
                "has_any_insulin": has_any_insulin,
                "oral_agents_rows": oral_count,
                "has_non_insulin_agents": oral_count > 0,
                "cbg_rows": cbg_num,
                "has_cbg": cbg_num > 0,
                "blood_ketone_rows": ket_num,
                "has_blood_ketone": ket_num > 0,
                "sheet_matches_filename": (len(sheets) > 0 and sheets[0] == raw_id),
                "schema_signature": hash_identifier("|".join(original_cols), 8),
            }
        )

        # Select 3 representative pseudonymous traces for chart 05
        meal_series = df["dietary_intake"].fillna("").astype(str).str.strip()
        meal_marker = (meal_series != "") & (~meal_series.str.lower().isin(DIET_PLACEHOLDERS))
        trace_df = pd.DataFrame({"timestamp": ts_parsed, "cgm": cgm_num, "meal_marker": meal_marker}).dropna(subset=["timestamp"]).sort_values("timestamp")
        if cohort == "T1DM" and not picked_t1:
            sample_traces.append((f"{pseudo_session} (T1DM)", trace_df))
            picked_t1 = True
        elif cohort == "T2DM" and not picked_t2_regular and cgm_missing == 0:
            sample_traces.append((f"{pseudo_session} (T2DM)", trace_df))
            picked_t2_regular = True
        elif cohort == "T2DM" and not picked_t2_gap and cgm_missing > 0:
            sample_traces.append((f"{pseudo_session} (T2DM w/ sensor-swap gap)", trace_df))
            picked_t2_gap = True

    mapping_df = pd.DataFrame(mapping_rows).sort_values(["cohort", "pseudo_session_id"])
    mapping_csv = reports_dir / "PATIENT_MAPPING.csv"
    mapping_df.to_csv(mapping_csv, index=False)

    quality_df = pd.DataFrame(quality_rows).sort_values(["cohort", "pseudo_session_id"])
    quality_csv = reports_dir / "DATA_QUALITY_REPORT.csv"
    quality_df.to_csv(quality_csv, index=False)

    viz_paths = generate_visualizations(
        viz_dir=viz_dir,
        quality_df=quality_df,
        all_cgm_by_cohort=all_cgm_by_cohort,
        all_diffs_by_cohort=all_diffs_by_cohort,
        sample_traces=sample_traces,
        summary_stats=summary_stats,
    )

    return {
        "inventory_count": int(len(inventory_df)),
        "sessions_count": int(len(quality_df)),
        "t1dm_sessions": int((quality_df["cohort"] == "T1DM").sum()),
        "t2dm_sessions": int((quality_df["cohort"] == "T2DM").sum()),
        "t1dm_unique_patients": int(mapping_df.loc[mapping_df["cohort"] == "T1DM", "pseudo_patient_id"].nunique()),
        "t2dm_unique_patients": int(mapping_df.loc[mapping_df["cohort"] == "T2DM", "pseudo_patient_id"].nunique()),
        "summary_matches": int((mapping_df["id_match_status"] == "EXACT_MATCH").sum()),
        "total_size_bytes": int(inventory_df["size_bytes"].sum()),
        "visualizations": [p.as_posix() for p in viz_paths],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Phase 2 inspection for ShanghaiT1DM/T2DM datasets.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Path to raw datasets directory.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/phase_2"), help="Output directory for reports.")
    args = parser.parse_args()

    result = run_inspection(args.raw_dir, args.reports_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
