"""Conservative meal description and quantity parser (no carbohydrate inference)."""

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
)

WEIGHT_G_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|g)\b", re.IGNORECASE)
VOLUME_ML_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*(ml)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedMealResult:
    """Result of parsing a single meal entry conservatively."""

    parsing_status: str
    parsed_food_weight_g: float | None
    parsed_food_volume_ml: float | None
    parsed_item_count: int | None
    weight_unit: str | None
    original_quantity: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_meal_entry(en_text: Any, zh_text: Any = None) -> ParsedMealResult:
    """Parse one meal cell conservatively without inferring carbohydrates."""
    en_clean = "" if pd.isna(en_text) else str(en_text).strip()
    zh_clean = "" if pd.isna(zh_text) else str(zh_text).strip()

    if not en_clean and not zh_clean:
        return ParsedMealResult("missing_empty", None, None, None, None, None)

    en_lower = en_clean.lower()
    zh_lower = zh_clean.lower()

    if en_lower in MEAL_PLACEHOLDERS or (not en_clean and zh_lower in MEAL_PLACEHOLDERS):
        return ParsedMealResult("placeholder_missing", None, None, None, None, None)

    if any(pat in en_lower for pat in FASTING_PATTERNS):
        return ParsedMealResult("fasting_note", None, None, 0, None, None)

    text_for_qty = en_clean if en_clean else zh_clean
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", text_for_qty) if ln.strip()]
    item_count = len(lines) if lines else 1

    weight_matches = WEIGHT_G_PATTERN.findall(text_for_qty)
    vol_matches = VOLUME_ML_PATTERN.findall(text_for_qty)

    total_g = 0.0
    if weight_matches:
        for num_str, unit in weight_matches:
            val = float(num_str)
            total_g += val * 1000.0 if unit.lower() == "kg" else val

    total_ml = sum(float(num_str) for num_str, _ in vol_matches) if vol_matches else 0.0
    qty_tokens = [f"{n}{u}" for n, u in weight_matches] + [f"{n}{u}" for n, u in vol_matches]
    orig_qty = "; ".join(qty_tokens) if qty_tokens else None

    if weight_matches:
        return ParsedMealResult(
            parsing_status="parsed_weight",
            parsed_food_weight_g=round(total_g, 3),
            parsed_food_volume_ml=round(total_ml, 3) if vol_matches else None,
            parsed_item_count=item_count,
            weight_unit="g",
            original_quantity=orig_qty,
        )

    if vol_matches:
        return ParsedMealResult(
            parsing_status="parsed_volume",
            parsed_food_weight_g=None,
            parsed_food_volume_ml=round(total_ml, 3),
            parsed_item_count=item_count,
            weight_unit="ml",
            original_quantity=orig_qty,
        )

    if en_clean or zh_clean:
        return ParsedMealResult(
            parsing_status="unitless_meal",
            parsed_food_weight_g=None,
            parsed_food_volume_ml=None,
            parsed_item_count=item_count,
            weight_unit=None,
            original_quantity=None,
        )

    return ParsedMealResult("unparsed", None, None, None, None, None)


def parse_session_meals(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, list[MealEvent]]:
    """Extract canonical MealEvent rows and row-aligned meal columns for a session."""
    df = cleaned_df.copy()
    events: list[MealEvent] = []

    statuses: list[str] = []
    weights_g: list[float | None] = []
    volumes_ml: list[float | None] = []
    real_flags: list[int] = []
    weight_avail_flags: list[int] = []

    for idx in df.index:
        en_val = df.at[idx, "dietary_intake"]
        zh_val = df.at[idx, "dietary_intake_zh"]
        res = parse_meal_entry(en_val, zh_val)

        statuses.append(res.parsing_status)
        weights_g.append(res.parsed_food_weight_g)
        volumes_ml.append(res.parsed_food_volume_ml)
        is_real_meal = int(res.parsing_status in {"parsed_weight", "parsed_volume", "unitless_meal"})
        real_flags.append(is_real_meal)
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
                    zh_header_variant=str(df.at[idx, "zh_header_variant"]),
                    source_file=str(df.at[idx, "source_file"]),
                )
            )

    df["meal_parsing_status"] = statuses
    df["meal_event_flag"] = real_flags
    df["meal_food_weight_g"] = pd.Series(weights_g, dtype="float64")
    df["meal_food_volume_ml"] = pd.Series(volumes_ml, dtype="float64")
    df["meal_weight_available_flag"] = weight_avail_flags
    return df, events
