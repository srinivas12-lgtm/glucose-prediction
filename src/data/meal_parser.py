"""Independent bilingual meal description and quantity parser (Phase 3.1).

Processes English (`Dietary intake`) and Chinese (`饮食` / `进食量`) independently,
handling Cases A–E without inferring carbohydrates or discarding valid Chinese entries.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.data.schema import MealEvent

MEAL_PLACEHOLDERS = {
    "data not available",
    "not available",
    "/",
    "-",
    "na",
    "n/a",
    "none",
    "未记录",
}

FASTING_PATTERNS = (
    "fasting for examination",
    "fasting for medical examination",
    "空腹检查",
)

WEIGHT_G_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|g|千克|公斤|克)", re.IGNORECASE)
VOLUME_ML_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|毫升)", re.IGNORECASE)


@dataclass(frozen=True)
class SingleLangParse:
    """Parsed summary of a single language meal column."""

    status: str
    weight_g: float | None
    volume_ml: float | None
    item_count: int | None
    weight_unit: str | None
    qty_tokens: tuple[str, ...]
    raw_text: str


@dataclass(frozen=True)
class BilingualMealResult:
    """Combined bilingual parsing outcome following Cases A–E."""

    parsing_status: str
    bilingual_status: str
    bilingual_conflict: bool
    en_parsed_status: str
    zh_parsed_status: str
    parsed_food_weight_g: float | None
    parsed_food_volume_ml: float | None
    parsed_item_count: int | None
    weight_unit: str | None
    original_quantity: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_single_language(text: Any) -> SingleLangParse:
    clean = "" if pd.isna(text) else str(text).strip()
    if not clean:
        return SingleLangParse("missing_empty", None, None, None, None, (), "")

    lower = clean.lower()
    if lower in MEAL_PLACEHOLDERS:
        return SingleLangParse("placeholder_missing", None, None, None, None, (), clean)

    if any(pat in lower for pat in FASTING_PATTERNS):
        return SingleLangParse("fasting_note", None, None, 0, None, (), clean)

    lines = [ln.strip() for ln in re.split(r"[\r\n]+", clean) if ln.strip()]
    item_count = len(lines) if lines else 1

    weight_matches = WEIGHT_G_PATTERN.findall(clean)
    vol_matches = VOLUME_ML_PATTERN.findall(clean)

    total_g = 0.0
    if weight_matches:
        for num_str, unit in weight_matches:
            val = float(num_str)
            u_low = unit.lower()
            total_g += val * 1000.0 if u_low in {"kg", "千克", "公斤"} else val

    total_ml = sum(float(num_str) for num_str, _ in vol_matches) if vol_matches else 0.0
    qty_tokens = tuple(
        [f"{n}{u}" for n, u in weight_matches] + [f"{n}{u}" for n, u in vol_matches]
    )

    if weight_matches:
        return SingleLangParse(
            status="parsed_weight",
            weight_g=round(total_g, 3),
            volume_ml=round(total_ml, 3) if vol_matches else None,
            item_count=item_count,
            weight_unit="g",
            qty_tokens=qty_tokens,
            raw_text=clean,
        )

    if vol_matches:
        return SingleLangParse(
            status="parsed_volume",
            weight_g=None,
            volume_ml=round(total_ml, 3),
            item_count=item_count,
            weight_unit="ml",
            qty_tokens=qty_tokens,
            raw_text=clean,
        )

    return SingleLangParse(
        status="unitless_meal",
        weight_g=None,
        volume_ml=None,
        item_count=item_count,
        weight_unit=None,
        qty_tokens=(),
        raw_text=clean,
    )


def _is_non_real(status: str) -> bool:
    return status in {"missing_empty", "placeholder_missing"}


def _detect_bilingual_conflict(en: SingleLangParse, zh: SingleLangParse) -> bool:
    """Detect conflicting quantities, units, or incompatible unitless descriptions."""
    if en.status == "fasting_note" and zh.status == "fasting_note":
        return False
    if en.status != zh.status:
        return True
    if en.status == "parsed_weight":
        w_diff = abs((en.weight_g or 0.0) - (zh.weight_g or 0.0)) > 0.1
        v_diff = abs((en.volume_ml or 0.0) - (zh.volume_ml or 0.0)) > 0.1
        return w_diff or v_diff
    if en.status == "parsed_volume":
        return abs((en.volume_ml or 0.0) - (zh.volume_ml or 0.0)) > 0.1
    if en.status == "unitless_meal":
        # If both sides are ASCII-only (same script) and text differs, flag conflict
        if en.raw_text.isascii() and zh.raw_text.isascii():
            return en.raw_text.lower() != zh.raw_text.lower()
        return (en.item_count or 0) != (zh.item_count or 0)
    return False


def parse_meal_entry(en_text: Any, zh_text: Any = None) -> BilingualMealResult:
    """Parse English and Chinese meal fields independently following Cases A–E."""
    en = _parse_single_language(en_text)
    zh = _parse_single_language(zh_text)

    en_missing = _is_non_real(en.status)
    zh_missing = _is_non_real(zh.status)

    # Case E: both empty or placeholders
    if en_missing and zh_missing:
        status = (
            "placeholder_missing"
            if ("placeholder_missing" in {en.status, zh.status})
            else "missing_empty"
        )
        return BilingualMealResult(
            parsing_status=status,
            bilingual_status="both_placeholder_missing" if status == "placeholder_missing" else "both_empty",
            bilingual_conflict=False,
            en_parsed_status=en.status,
            zh_parsed_status=zh.status,
            parsed_food_weight_g=None,
            parsed_food_volume_ml=None,
            parsed_item_count=None,
            weight_unit=None,
            original_quantity=None,
        )

    # Case A: English missing/placeholder, Chinese valid
    if en_missing and not zh_missing:
        b_status = "fasting_note" if zh.status == "fasting_note" else "zh_only_valid"
        return BilingualMealResult(
            parsing_status=zh.status,
            bilingual_status=b_status,
            bilingual_conflict=False,
            en_parsed_status=en.status,
            zh_parsed_status=zh.status,
            parsed_food_weight_g=zh.weight_g,
            parsed_food_volume_ml=zh.volume_ml,
            parsed_item_count=zh.item_count,
            weight_unit=zh.weight_unit,
            original_quantity="; ".join(zh.qty_tokens) if zh.qty_tokens else None,
        )

    # Case B: English valid, Chinese missing/placeholder
    if not en_missing and zh_missing:
        b_status = "fasting_note" if en.status == "fasting_note" else "en_only_valid"
        return BilingualMealResult(
            parsing_status=en.status,
            bilingual_status=b_status,
            bilingual_conflict=False,
            en_parsed_status=en.status,
            zh_parsed_status=zh.status,
            parsed_food_weight_g=en.weight_g,
            parsed_food_volume_ml=en.volume_ml,
            parsed_item_count=en.item_count,
            weight_unit=en.weight_unit,
            original_quantity="; ".join(en.qty_tokens) if en.qty_tokens else None,
        )

    # Fasting in both
    if en.status == "fasting_note" and zh.status == "fasting_note":
        return BilingualMealResult(
            parsing_status="fasting_note",
            bilingual_status="fasting_note",
            bilingual_conflict=False,
            en_parsed_status=en.status,
            zh_parsed_status=zh.status,
            parsed_food_weight_g=None,
            parsed_food_volume_ml=None,
            parsed_item_count=0,
            weight_unit=None,
            original_quantity=None,
        )

    # Case D vs Case C: both non-empty real entries
    if _detect_bilingual_conflict(en, zh):
        qty_parts = []
        if en.qty_tokens:
            qty_parts.append(f"EN:{';'.join(en.qty_tokens)}")
        if zh.qty_tokens:
            qty_parts.append(f"ZH:{';'.join(zh.qty_tokens)}")
        return BilingualMealResult(
            parsing_status="bilingual_conflict",
            bilingual_status="bilingual_conflict",
            bilingual_conflict=True,
            en_parsed_status=en.status,
            zh_parsed_status=zh.status,
            parsed_food_weight_g=None,  # exclude conflicting weights from numerical model inputs
            parsed_food_volume_ml=None,
            parsed_item_count=en.item_count,
            weight_unit=None,
            original_quantity=" | ".join(qty_parts) if qty_parts else None,
        )

    # Case C: bilingual aligned (emit one unified event, no duplicates)
    return BilingualMealResult(
        parsing_status=en.status,
        bilingual_status="bilingual_aligned",
        bilingual_conflict=False,
        en_parsed_status=en.status,
        zh_parsed_status=zh.status,
        parsed_food_weight_g=en.weight_g,
        parsed_food_volume_ml=en.volume_ml,
        parsed_item_count=en.item_count,
        weight_unit=en.weight_unit,
        original_quantity="; ".join(en.qty_tokens) if en.qty_tokens else None,
    )


def parse_session_meals(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, list[MealEvent]]:
    """Extract canonical bilingual MealEvent rows and row-aligned meal columns."""
    df = cleaned_df.copy()
    events: list[MealEvent] = []

    statuses: list[str] = []
    bilingual_statuses: list[str] = []
    conflict_flags: list[int] = []
    weights_g: list[float | None] = []
    volumes_ml: list[float | None] = []
    real_flags: list[int] = []
    weight_avail_flags: list[int] = []

    real_statuses = {"parsed_weight", "parsed_volume", "unitless_meal", "bilingual_conflict"}

    for idx in df.index:
        en_val = df.at[idx, "dietary_intake"]
        zh_val = df.at[idx, "dietary_intake_zh"]
        res = parse_meal_entry(en_val, zh_val)

        statuses.append(res.parsing_status)
        bilingual_statuses.append(res.bilingual_status)
        conflict_flags.append(int(res.bilingual_conflict))
        weights_g.append(res.parsed_food_weight_g)
        volumes_ml.append(res.parsed_food_volume_ml)
        real_flags.append(int(res.parsing_status in real_statuses))
        weight_avail_flags.append(int(res.parsed_food_weight_g is not None))

        if res.parsing_status != "missing_empty":
            ts = df.at[idx, "timestamp"]
            ts_str = ts.isoformat() if pd.notna(ts) else str(df.at[idx, "timestamp_raw"])
            events.append(
                MealEvent(
                    patient_id=str(df.at[idx, "patient_id"]),
                    session_id=str(df.at[idx, "session_id"]),
                    cohort=str(df.at[idx, "cohort"]),
                    timestamp=ts_str,
                    original_description=None if pd.isna(en_val) else str(en_val).strip(),
                    original_description_zh=None if pd.isna(zh_val) else str(zh_val).strip(),
                    original_quantity=res.original_quantity,
                    parsed_food_weight_g=res.parsed_food_weight_g,
                    parsed_food_volume_ml=res.parsed_food_volume_ml,
                    parsed_item_count=res.parsed_item_count,
                    weight_unit=res.weight_unit,
                    parsing_status=res.parsing_status,
                    bilingual_status=res.bilingual_status,
                    bilingual_conflict=res.bilingual_conflict,
                    en_parsed_status=res.en_parsed_status,
                    zh_parsed_status=res.zh_parsed_status,
                    zh_header_variant=str(df.at[idx, "zh_header_variant"]),
                    source_file=str(df.at[idx, "source_file"]),
                )
            )

    df["meal_parsing_status"] = statuses
    df["meal_bilingual_status"] = bilingual_statuses
    df["meal_bilingual_conflict_flag"] = conflict_flags
    df["meal_event_flag"] = real_flags
    df["meal_food_weight_g"] = pd.Series(weights_g, dtype="float64")
    df["meal_food_volume_ml"] = pd.Series(volumes_ml, dtype="float64")
    df["meal_weight_available_flag"] = weight_avail_flags
    return df, events
