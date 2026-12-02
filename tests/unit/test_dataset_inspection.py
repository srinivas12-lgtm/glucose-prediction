"""Unit tests for Phase 2 read-only dataset inspection utilities using synthetic data only."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import pandas as pd

from scripts.inspect_datasets import (
    calculate_sampling_stats,
    count_numeric_and_nonnumeric,
    detect_missing_values,
    discover_raw_files,
    parse_patient_identifier,
    parse_timestamps,
    read_tabular_file,
    run_inspection,
)


def _create_synthetic_session(path: Path, start: str = "2025-01-01 08:00:00", periods: int = 8, include_gap: bool = False) -> None:
    timestamps = pd.date_range(start=start, periods=periods, freq="15min").tolist()
    if include_gap and len(timestamps) >= 3:
        timestamps.pop(2)
    glucose = [110.0 + i * 2.5 for i in range(len(timestamps))]
    df = pd.DataFrame(
        {
            "Date": timestamps,
            "CGM (mg / dl)": glucose,
            "CBG (mg / dl)": [None] * len(timestamps),
            "Blood Ketone (mmol / L)": [None] * len(timestamps),
            "Dietary intake": ["Bread 50 g" if i == 1 else ("data not available" if i == 3 else None) for i in range(len(timestamps))],
            "饮食": [None] * len(timestamps),
            "Insulin dose - s.c.": ["Novolin R, 4 IU" if i == 0 else None for i in range(len(timestamps))],
            "Non-insulin hypoglycemic agents": [None] * len(timestamps),
            "CSII - bolus insulin (Novolin R, IU)": [None] * len(timestamps),
            "CSII - basal insulin (Novolin R, IU / H)": [None] * len(timestamps),
            "Insulin dose - i.v.": [None] * len(timestamps),
        }
    )
    df.to_excel(path, index=False, sheet_name=path.stem)


def test_discover_raw_files_excludes_macosx_and_preserves_categories(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    t1_dir = raw_dir / "Shanghai_T1DM"
    t2_dir = raw_dir / "Shanghai_T2DM"
    mac_dir = raw_dir / "__MACOSX" / "Shanghai_T1DM"
    t1_dir.mkdir(parents=True)
    t2_dir.mkdir(parents=True)
    mac_dir.mkdir(parents=True)

    (t1_dir / "9001_0_20250101.xlsx").write_bytes(b"placeholder")
    (t1_dir / ".DS_Store").write_bytes(b"meta")
    (t2_dir / "9002_0_20250102.csv").write_text("Date,CGM\n", encoding="utf-8")
    (mac_dir / "._9001_0_20250101.xlsx").write_bytes(b"fork")
    (raw_dir / "Shanghai_T1DM_Summary.xlsx").write_bytes(b"summary")

    found = discover_raw_files(raw_dir)
    rel_names = [p.name for _, p in found]
    assert "9001_0_20250101.xlsx" in rel_names
    assert "9002_0_20250102.csv" in rel_names
    assert "Shanghai_T1DM_Summary.xlsx" in rel_names
    assert "._9001_0_20250101.xlsx" not in rel_names
    categories = {p.name: cat for cat, p in found}
    assert categories["9001_0_20250101.xlsx"] == "T1DM"
    assert categories["9002_0_20250102.csv"] == "T2DM"


def test_read_tabular_file_supports_xlsx_csv_and_flags_metadata(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "9001_0_20250101.xlsx"
    _create_synthetic_session(xlsx_path)
    df_xlsx, sheets, err_xlsx = read_tabular_file(xlsx_path)
    assert err_xlsx is None
    assert df_xlsx is not None and len(df_xlsx) == 8
    assert sheets == ["9001_0_20250101"]

    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"Date": ["2025-01-01 00:00:00"], "CGM (mg / dl)": [120.0]}).to_csv(csv_path, index=False)
    df_csv, _, err_csv = read_tabular_file(csv_path)
    assert err_csv is None
    assert df_csv is not None and len(df_csv) == 1

    ds_path = tmp_path / ".DS_Store"
    ds_path.write_bytes(b"junk")
    df_ds, _, note_ds = read_tabular_file(ds_path)
    assert df_ds is None
    assert note_ds == "macOS metadata file"


def test_parse_patient_identifier() -> None:
    parsed = parse_patient_identifier("9002_1_20250105")
    assert parsed.base_id == "9002"
    assert parsed.visit_index == "1"
    assert parsed.date_tag == "20250105"


def test_detect_missing_values_handles_nan_and_slash_marker() -> None:
    df = pd.DataFrame(
        {
            "col_a": [1.0, None, 3.0],
            "col_b": ["12.3", "/", " / "],
        }
    )
    missing = detect_missing_values(df, slash_as_missing=True)
    assert missing["col_a"] == 1
    assert missing["col_b"] == 2


def test_parse_timestamps_and_calculate_sampling_stats() -> None:
    raw = pd.Series(
        [
            "2025-01-01 08:00:00.000",
            "2025-01-01 08:15:00.000",
            "2025-01-01 08:29:59.990",  # sub-second jitter (~899.99s)
            "2025-01-01 08:29:59.990",  # duplicate
            "2025-01-01 09:00:00.000",  # ~30-min gap
            "not-a-timestamp",           # invalid
        ]
    )
    parsed = parse_timestamps(raw)
    stats = calculate_sampling_stats(parsed)
    assert stats["invalid_timestamps"] == 1
    assert stats["duplicate_timestamps"] == 1
    assert stats["interval_min_minutes"] == 0.0
    assert stats["interval_max_minutes"] == 30.0
    assert stats["interval_mode_minutes"] == 15.0
    assert stats["exact_mode_interval_count"] == 1
    assert stats["subsecond_jitter_count"] == 1
    assert stats["gap_count_gt_mode"] == 1


def test_count_numeric_and_nonnumeric_separates_confirmed_zeros() -> None:
    s = pd.Series([None, 0.0, 4.5, "0", "temporarily suspend insulin delivery"])
    pos, zero, nonnum = count_numeric_and_nonnumeric(s)
    assert pos == 1
    assert zero == 2
    assert nonnum == 1


def test_run_inspection_generates_reports_and_pseudonymous_outputs(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    t1_dir = raw_dir / "Shanghai_T1DM"
    t2_dir = raw_dir / "Shanghai_T2DM"
    t1_dir.mkdir(parents=True)
    t2_dir.mkdir(parents=True)
    reports_dir = tmp_path / "reports"

    _create_synthetic_session(t1_dir / "9001_0_20250101.xlsx", periods=10)
    _create_synthetic_session(t2_dir / "9002_0_20250102.xlsx", periods=10, include_gap=True)

    pd.DataFrame(
        {
            "Patient Number": ["9001_0_20250101"],
            "Age (years)": [30],
            "HbA1c (mmol/mol)": ["/"],
        }
    ).to_excel(raw_dir / "Shanghai_T1DM_Summary.xlsx", index=False, sheet_name="T1DM")

    pd.DataFrame(
        {
            "Patient Number": ["9002_0_20250102"],
            "Age (years)": [55],
            "HbA1c (mmol/mol)": [60.0],
        }
    ).to_excel(raw_dir / "Shanghai_T2DM_Summary.xlsx", index=False, sheet_name="T2DM")

    result = run_inspection(raw_dir=raw_dir, reports_dir=reports_dir)
    assert result["inventory_count"] == 4
    assert result["sessions_count"] == 2
    assert result["summary_matches"] == 2

    inv_csv = reports_dir / "FILE_INVENTORY.csv"
    map_csv = reports_dir / "PATIENT_MAPPING.csv"
    qual_csv = reports_dir / "DATA_QUALITY_REPORT.csv"
    assert inv_csv.exists()
    assert map_csv.exists()
    assert qual_csv.exists()

    map_text = map_csv.read_text(encoding="utf-8")
    assert "9001_0_20250101" not in map_text
    assert "9002_0_20250102" not in map_text
    assert "T1_P01_V0" in map_text
    assert "T2_P001_V0" in map_text
