# Meal Parsing Report (Phase 3 — Updated in Phase 3.1)

> [!NOTE]
> **Updated in Phase 3.1:** Independent bilingual parsing (Cases A–E) detected `83` bilingual quantity/unit conflicts (`2` T1DM, `81` T2DM). See [BILINGUAL_MEAL_PARSING_REPORT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_3_1/BILINGUAL_MEAL_PARSING_REPORT.md) for the active counts.

## 1. Conservative Parsing Policy

Implemented in [meal_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/meal_parser.py):
- **No carbohydrate estimation:** Food item weights (`g`/`kg`) and volumes (`ml`) are extracted strictly as recorded; carbohydrates are **never** inferred from food weight.
- **Placeholder exclusion:** `"data not available"`, `"Data not available"`, and `"未记录"` are classified as `placeholder_missing` (`meal_event_flag = 0`).
- **Fasting-note exclusion:** `"fasting for examination"` and `"Fasting for medical examination"` are classified as `fasting_note` (`meal_event_flag = 0`), never as meals.
- **Header variant preservation:** `饮食` (`107` T2DM, `16` T1DM) and `进食量` (`2` T2DM) are recorded explicitly in `zh_header_variant`.

---

## 2. Verified Meal Parsing Counts

| Cohort | `zh_header_variant` | `parsed_weight` (`g`) | `parsed_volume` (`ml` only) | `unitless_meal` | `fasting_note` | `placeholder_missing` | Total Non-Empty Meal Rows |
|---|---|---:|---:|---:|---:|---:|---:|
| `T1DM` | `饮食` | 399 | 0 | 7 | 1 | 135 | 542 |
| `T2DM` | `饮食` | 2,951 | 54 | 6 | 1 | 741 | 3,753 |
| `T2DM` | `进食量` | 51 | 0 | 0 | 0 | 4 | 55 |
| **Total** | | **3,401** | **54** | **13** | **2** | **880** | **4,350** |

- **Valid real meal events (`meal_event_flag = 1`):** `3,468` (`406` T1DM + `3,062` T2DM), consisting of `3,401` `parsed_weight` (`g`), `54` `parsed_volume` (`ml`), and `13` `unitless_meal`.
- **Unitless / fasting inspection findings:** Earlier Phase 2.1 checks flagged `12` T1DM + `21` T2DM meal strings lacking ` g`/` ml` with spaces. Detailed inspection in Phase 3 showed `18` of those (`4` T1DM + `14` T2DM) actually contain compact weights without spaces (e.g., `50g`, `100g`, `400g`), `2` are fasting notes (`1` T1DM, `1` T2DM), and `13` (`7` T1DM, `6` T2DM) are genuinely unitless count/dish descriptions (e.g., `"1 loaf of bread"`, `"Pork rib noodles"`).
- **`进食量` vs `饮食` investigation:** In the `2` T2DM sessions using `进食量`, `51` real meal entries align 1-to-1 with English `Dietary intake` (`parsed_weight`), and `4` entries are `"未记录"` placeholders aligned with `"data not available"`. Both columns represent identical meal logging semantics, while `zh_header_variant` remains preserved in canonical outputs.
- **Unparsed non-empty anomalies:** `0`.
