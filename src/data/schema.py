"""Canonical internal data structures and schema definitions for GlucoPredict AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


CANONICAL_TIMESERIES_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "cgm",
    "cbg",
    "blood_ketone",
    "dietary_intake",
    "dietary_intake_zh",
    "insulin_sc",
    "non_insulin_agents",
    "csii_bolus",
    "csii_basal",
    "insulin_iv",
)


@dataclass(frozen=True)
class CGMObservation:
    """Canonical CGM glucose observation record."""

    patient_id: str
    session_id: str
    cohort: str
    timestamp: str
    glucose_value: float | None
    glucose_unit: str
    unit_source: str
    source_file: str
    cgm_status: str
    is_sensor_floor: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MealEvent:
    """Canonical bilingual meal event record (no carbohydrate inference)."""

    patient_id: str
    session_id: str
    cohort: str
    timestamp: str
    original_description: str | None
    original_description_zh: str | None
    original_quantity: str | None
    parsed_food_weight_g: float | None
    parsed_food_volume_ml: float | None
    parsed_item_count: int | None
    weight_unit: str | None
    parsing_status: str
    bilingual_status: str
    bilingual_conflict: bool
    en_parsed_status: str
    zh_parsed_status: str
    zh_header_variant: str
    source_file: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InsulinEvent:
    """Canonical per-formulation insulin event preserving identity, route, unit, and zero vs missing."""

    patient_id: str
    session_id: str
    cohort: str
    timestamp: str
    insulin_type: str
    insulin_route: str
    dose_value: float | None
    dose_unit: str | None
    event_status: str
    original_description: str | None
    source_file: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MedicationEvent:
    """Canonical per-agent non-insulin medication event preserving identity and original unit."""

    patient_id: str
    session_id: str
    cohort: str
    timestamp: str
    medication_name: str
    dose_value: float | None
    dose_unit: str | None
    event_status: str
    original_description: str | None
    source_file: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SchemaMappingRecord:
    """Audit record mapping a raw Excel column header to a canonical column."""

    cohort: str
    source_file: str
    sheet_name: str
    original_header: str
    canonical_column: str
    unit_status: str
    inferred_unit: str | None
    zh_header_variant: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
