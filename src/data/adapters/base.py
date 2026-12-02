"""Shared read-only Excel schema adapter logic for ShanghaiT1DM and ShanghaiT2DM."""

from __future__ import annotations

import hashlib
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.schema import CANONICAL_TIMESERIES_COLUMNS, SchemaMappingRecord


@dataclass
class LoadedSession:
    """Normalized raw dataframe and provenance metadata for one patient session."""

    cohort: str
    patient_id: str
    session_id: str
    visit_index: str
    date_tag: str
    pseudo_patient_id: str
    pseudo_session_id: str
    source_file: str
    sheet_name: str
    sheet_matches_filename: bool
    unit_status: str
    zh_header_variant: str
    unexpected_columns: list[str]
    schema_mappings: list[SchemaMappingRecord]
    dataframe: pd.DataFrame


def parse_session_stem(stem: str) -> tuple[str, str, str]:
    """Parse `<base_id>_<visit_index>_<YYYYMMDD>` stem into components."""
    parts = stem.strip().split("_")
    if len(parts) < 2 or not parts[0]:
        raise ValueError(f"Malformed session filename stem '{stem}'; expected '<base_id>_<visit>_<date>'.")
    base_id = parts[0]
    visit_index = parts[1]
    date_tag = parts[2] if len(parts) >= 3 else ""
    return base_id, visit_index, date_tag


def make_pseudonym(cohort: str, raw_id: str) -> str:
    """Create a deterministic pseudonymous identifier prefix without exposing raw IDs."""
    digest = hashlib.sha256(f"{cohort}:{raw_id}".encode("utf-8")).hexdigest()[:8]
    prefix = "T1" if cohort == "T1DM" else "T2"
    return f"{prefix}_{digest}"


def _compact_header(header: Any) -> str:
    return re.sub(r"\s+", " ", str(header).strip())


def map_raw_column(header: Any) -> tuple[str | None, str, str | None, str | None]:
    """Map an observed raw Excel header to `(canonical, unit_status, unit, zh_variant)`.

    Handles whitespace, punctuation/comma omissions, unitless headers, and
    known Chinese variants (`饮食`, `进食量`, `胰岛素泵基础量 (Novolin R, IU / H)`).
    """
    raw_str = str(header)
    compact = _compact_header(raw_str)
    lower = compact.lower()

    if lower == "date":
        return "timestamp", "explicit", "timestamp", None

    if lower.startswith("cgm"):
        if "mg" in lower and "dl" in lower:
            return "cgm", "explicit_header", "mg/dL", None
        return "cgm", "inferred_range_unverified", "mg/dL", None

    if lower.startswith("cbg"):
        if "mg" in lower and "dl" in lower:
            return "cbg", "explicit_header", "mg/dL", None
        return "cbg", "inferred_unverified", "mg/dL", None

    if lower.startswith("blood ketone"):
        if "mmol" in lower:
            return "blood_ketone", "explicit_header", "mmol/L", None
        return "blood_ketone", "inferred_unverified", "mmol/L", None

    if lower == "dietary intake":
        return "dietary_intake", "explicit_header", "text/g/ml", None

    if compact == "饮食":
        return "dietary_intake_zh", "explicit_header", "text/g/ml", "饮食"

    if compact == "进食量":
        return "dietary_intake_zh", "explicit_header", "text/g/ml", "进食量"

    if lower == "insulin dose - s.c.":
        return "insulin_sc", "explicit_header", "IU_text", None

    if lower == "non-insulin hypoglycemic agents":
        return "non_insulin_agents", "explicit_header", "mg/g_text", None

    if lower.startswith("csii - bolus insulin"):
        if "iu" in lower:
            return "csii_bolus", "explicit_header", "IU", None
        return "csii_bolus", "inferred_unverified", "IU", None

    if lower.startswith("csii - basal insulin") or compact.startswith("胰岛素泵基础量"):
        if "iu" in lower:
            zh_var = "胰岛素泵基础量" if compact.startswith("胰岛素泵基础量") else None
            return "csii_basal", "explicit_header", "IU/h", zh_var
        return "csii_basal", "inferred_unverified", "IU/h", None

    if lower == "insulin dose - i.v.":
        return "insulin_iv", "explicit_header", "IU_text", None

    return None, "unknown", None, None


class BaseShanghaiAdapter:
    """Base read-only Excel adapter for ShanghaiT1DM and ShanghaiT2DM cohorts."""

    cohort: str = ""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.files = self._discover_excel_files()

    def _discover_excel_files(self) -> list[Path]:
        if not self.data_dir.exists():
            return []
        files: list[Path] = []
        for path in sorted(self.data_dir.iterdir()):
            if not path.is_file():
                continue
            if path.name.startswith("._") or path.name == ".DS_Store":
                continue
            if path.suffix.lower() in {".xls", ".xlsx"}:
                files.append(path)
        return files

    def load_session(self, file_path: Path) -> LoadedSession:
        """Read and schema-normalize one Excel session file without modifying raw data."""
        if not file_path.exists():
            raise FileNotFoundError(f"Session file does not exist: {file_path}")

        base_id, visit_index, date_tag = parse_session_stem(file_path.stem)
        session_id = file_path.stem

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                excel = pd.ExcelFile(file_path)
                if not excel.sheet_names:
                    raise ValueError(f"Workbook has no sheets: {file_path.name}")
                sheet_name = str(excel.sheet_names[0])
                raw_df = pd.read_excel(file_path, sheet_name=0)
        except Exception as exc:
            raise ValueError(f"Failed to read Excel session '{file_path.name}': {exc}") from exc

        rename_map: dict[Any, str] = {}
        unexpected_columns: list[str] = []
        mappings: list[SchemaMappingRecord] = []
        cgm_unit_status = "explicit_header"
        zh_header_variant = "none"

        for orig_col in raw_df.columns:
            canonical, unit_status, inferred_unit, zh_var = map_raw_column(orig_col)
            if canonical is None:
                unexpected_columns.append(str(orig_col))
                mappings.append(
                    SchemaMappingRecord(
                        cohort=self.cohort,
                        source_file=file_path.name,
                        sheet_name=sheet_name,
                        original_header=str(orig_col),
                        canonical_column="UNEXPECTED",
                        unit_status="unknown",
                        inferred_unit=None,
                        zh_header_variant=None,
                    )
                )
                continue

            if canonical in rename_map.values():
                raise ValueError(
                    f"Duplicate canonical column '{canonical}' mapped in '{file_path.name}'"
                )
            rename_map[orig_col] = canonical
            if canonical == "cgm":
                cgm_unit_status = unit_status
            if canonical == "dietary_intake_zh" and zh_var is not None:
                zh_header_variant = zh_var

            mappings.append(
                SchemaMappingRecord(
                    cohort=self.cohort,
                    source_file=file_path.name,
                    sheet_name=sheet_name,
                    original_header=str(orig_col),
                    canonical_column=canonical,
                    unit_status=unit_status,
                    inferred_unit=inferred_unit,
                    zh_header_variant=zh_var,
                )
            )

        mapped_cols = set(rename_map.values())
        required = {"timestamp", "cgm"}
        missing_required = sorted(required - mapped_cols)
        if missing_required:
            raise ValueError(
                f"Session '{file_path.name}' missing required canonical columns {missing_required}; "
                f"found headers {list(raw_df.columns)}"
            )

        norm_df = raw_df.rename(columns=rename_map).copy()
        for col in CANONICAL_TIMESERIES_COLUMNS:
            if col not in norm_df.columns:
                norm_df[col] = pd.NA

        ordered_cols = list(CANONICAL_TIMESERIES_COLUMNS) + unexpected_columns
        norm_df = norm_df[ordered_cols]

        return LoadedSession(
            cohort=self.cohort,
            patient_id=base_id,
            session_id=session_id,
            visit_index=visit_index,
            date_tag=date_tag,
            pseudo_patient_id=make_pseudonym(self.cohort, base_id),
            pseudo_session_id=f"{make_pseudonym(self.cohort, base_id)}_V{visit_index}_{make_pseudonym(self.cohort, session_id)[-4:]}",
            source_file=file_path.name,
            sheet_name=sheet_name,
            sheet_matches_filename=(sheet_name == session_id),
            unit_status=cgm_unit_status,
            zh_header_variant=zh_header_variant,
            unexpected_columns=unexpected_columns,
            schema_mappings=mappings,
            dataframe=norm_df,
        )

    def load_all(self) -> list[LoadedSession]:
        """Load all discovered Excel sessions for this cohort."""
        return [self.load_session(fp) for fp in self.files]
