# Feature Schema Specification (Phase 3 — Superseded by Phase 3.1)

> [!NOTE]
> **Updated in Phase 3.1:** `session_has_any_insulin_log`, `cgm_is_sensor_floor`, `insulin_sc_iu`, and `oral_agent_dose_mg` were removed/replaced in Phase 3.1 (`65` leakage-free features). Refer to [UPDATED_FEATURE_SCHEMA.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_3_1/UPDATED_FEATURE_SCHEMA.md) and [FEATURE_LEAKAGE_AUDIT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_3_1/FEATURE_LEAKAGE_AUDIT.md) for the active specification.

> [!IMPORTANT]
> Academic research prototype only; features are strictly causal (`timestamp <= anchor_t`) and must never be interpreted as clinical treatment signals.

---

## 1. Model A — Strict Glucose-Only Baseline (`MODEL_A_FEATURES`, `1` Feature)

Implemented in [model_a.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/features/model_a.py) via `build_model_a_dataset()`:

| Index | Feature Name | Type | Unit | Description & Exclusion Guarantees |
|---:|---|---|---|---|
| 0 | `cgm_mg_dl` | `float32` | `mg/dL` | Historical continuous CGM reading (`>= 20.0` and `<= 600.0`; `39.6` sensor floor preserved). |

**Excluded from Model A:** Meals, insulin, oral medications, sensor-floor flags, demographics, laboratory values, patient IDs, and calendar/time-of-day features.

---

## 2. Model B — Multi-Input Features (`MODEL_B_FEATURES`, `19` Features)

Implemented in [model_b.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/features/model_b.py) via `build_model_b_dataset()`:

| Index | Feature Name | Type | Unit / Range | Source & Missingness Semantics |
|---:|---|---|---|---|
| 0 | `cgm_mg_dl` | `float32` | `mg/dL` | Historical CGM reading. |
| 1 | `cgm_is_sensor_floor` | `0/1` | binary | `1` when `cgm_mg_dl == 39.6` (sensor floor). |
| 2 | `meal_event_flag` | `0/1` | binary | `1` only for verified real meals (`parsed_weight`, `parsed_volume`, `unitless_meal`); `0` for placeholders/fasting notes/empty. |
| 3 | `meal_food_weight_g` | `float32` | `g` | Parsed food item weight (`0.0` when absent or unitless; **not** carbohydrate grams). |
| 4 | `meal_weight_available_flag` | `0/1` | binary | `1` when numeric food weight in grams was unambiguously parsed. |
| 5 | `insulin_sc_iu` | `float32` | `IU` | Parsed subcutaneous insulin dose (`0.0` when `insulin_sc_present_flag == 0`). |
| 6 | `insulin_sc_present_flag` | `0/1` | binary | `1` when `Insulin dose - s.c.` had a valid parsed dose. |
| 7 | `csii_bolus_iu` | `float32` | `IU` | Numeric CSII bolus dose (`0.0` when missing or anomalous). |
| 8 | `csii_bolus_present_flag` | `0/1` | binary | `1` for valid numeric CSII bolus (including confirmed zero). |
| 9 | `csii_bolus_confirmed_zero_flag` | `0/1` | binary | `1` **only** when `0` / `0.0` was explicitly recorded in `CSII - bolus`. |
| 10 | `csii_basal_iu_per_h` | `float32` | `IU/h` | Numeric CSII basal rate (`0.0` when missing or suspended). |
| 11 | `csii_basal_present_flag` | `0/1` | binary | `1` for valid numeric CSII basal rate (including confirmed zero). |
| 12 | `csii_basal_confirmed_zero_flag` | `0/1` | binary | `1` **only** when `0` / `0.0` was explicitly recorded in `CSII - basal`. |
| 13 | `insulin_suspend_flag` | `0/1` | binary | `1` when `"temporarily suspend insulin delivery"` was recorded. |
| 14 | `insulin_iv_iu` | `float32` | `IU` | Parsed intravenous insulin dose (`0.0` when absent or stray header). |
| 15 | `insulin_iv_present_flag` | `0/1` | binary | `1` when `Insulin dose - i.v.` had a valid parsed dose (stray header excluded). |
| 16 | `oral_agent_dose_mg` | `float32` | `mg` | Parsed non-insulin oral hypoglycemic medication sum (`0.0` when absent). |
| 17 | `oral_agent_present_flag` | `0/1` | binary | `1` when oral agent dose was validly parsed. |
| 18 | `session_has_any_insulin_log` | `0/1` | binary | Session-level flag distinguishing sessions with insulin records (`1`) from sessions lacking insulin logs (`0`). |

---

## 3. Shared Forecast Targets (`y`, Shape `(N, 2)`)

Both Model A and Model B use identical timestamp-aligned targets (`target_30m_mg_dl`, `target_60m_mg_dl`):
- `y[:, 0]` = CGM glucose (`mg/dL`) at `anchor_timestamp + 30 min` (`±0.5` min, same `segment_id`).
- `y[:, 1]` = CGM glucose (`mg/dL`) at `anchor_timestamp + 60 min` (`±0.5` min, same `segment_id`).
