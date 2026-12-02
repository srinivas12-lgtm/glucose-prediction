# Bilingual Meal Parsing Report (Phase 3.1)

## 1. Independent Bilingual Parsing Design

Updated [meal_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/meal_parser.py) to parse English (`Dietary intake`) and Chinese (`饮食` / `进食量`, supporting `克`, `千克`, `公斤`, `毫升`, `g`, `kg`, `ml`) independently across all five specified cases:

- **Case A (`zh_only_valid`):** English is missing/placeholder, Chinese is valid -> preserves Chinese meal & quantities.
- **Case B (`en_only_valid`):** English is valid, Chinese is missing/placeholder -> preserves English meal & quantities.
- **Case C (`bilingual_aligned`):** Both languages represent the same meal -> emits a single unified `MealEvent` (zero duplicates).
- **Case D (`bilingual_conflict`):** Both languages contain differing quantities, units, or incompatible descriptions -> preserves both `original_description` and `original_description_zh`, sets `bilingual_conflict=True` (`meal_bilingual_conflict_flag=1`), and excludes conflicting numeric weights (`meal_food_weight_g=0.0`, `meal_weight_available_flag=0`).
- **Case E (`both_placeholder_missing`):** Both fields contain placeholders (`"data not available"`, `"Data not available"`, `"未记录"`) -> `placeholder_missing` (`meal_event_flag=0`).

---

## 2. Verified Bilingual Outcomes on Actual Datasets (`4,350` Non-Empty Rows)

| Cohort | `bilingual_status` | `parsing_status` | `zh_header_variant` | Count |
|---|---|---|---|---:|
| `T1DM` | `bilingual_aligned` | `parsed_weight` (`g`) | `饮食` | 397 |
| `T1DM` | `bilingual_aligned` | `unitless_meal` | `饮食` | 7 |
| `T1DM` | `bilingual_conflict` | `bilingual_conflict` | `饮食` | 2 |
| `T1DM` | `both_placeholder_missing` | `placeholder_missing` | `饮食` | 135 |
| `T1DM` | `fasting_note` | `fasting_note` | `饮食` | 1 |
| `T2DM` | `bilingual_aligned` | `parsed_weight` (`g`) | `饮食` | 2,877 |
| `T2DM` | `bilingual_aligned` | `parsed_weight` (`g`) | `进食量` | 51 |
| `T2DM` | `bilingual_aligned` | `parsed_volume` (`ml`) | `饮食` | 52 |
| `T2DM` | `bilingual_aligned` | `unitless_meal` | `饮食` | 1 |
| `T2DM` | `bilingual_conflict` | `bilingual_conflict` | `饮食` | 81 |
| `T2DM` | `both_placeholder_missing` | `placeholder_missing` | `饮食` | 741 |
| `T2DM` | `both_placeholder_missing` | `placeholder_missing` | `进食量` | 4 |
| `T2DM` | `fasting_note` | `fasting_note` | `饮食` | 1 |

### Key Findings
- **`83` real bilingual conflicts detected (`2` T1DM, `81` T2DM):** Independent bilingual parsing exposed source discrepancies previously hidden when parsing English alone — including `10×` Chinese weight typos (e.g., `230 g` vs `2330g`, `100 g` vs `1100g`), mismatched item weights (`60 g` vs `50g`), `g` vs `ml` disagreements (`250 g` vs `250ml`), and unitless EN strings paired with weighted ZH strings (`"Roast pork"` vs `"烤肉400g"`, `"Pork rib noodles"` vs `"大排面150g"`). Excluding conflicted weights from `meal_food_weight_g` prevents corrupted values from entering Model B.
- **Cases A & B in raw data:** `0` rows in the raw dataset had a placeholder in one language and a valid meal in the other (both Cases A and B are verified in unit tests).
- **`进食量` vs `饮食`:** The `2` T2DM sessions using `进食量` show `51` `bilingual_aligned` (`parsed_weight`) entries and `4` `both_placeholder_missing` entries; `zh_header_variant` remains explicitly tracked.
- **No carbohydrate values invented:** All `3,468` valid meal events retain food weight/volume or unitless status only.
