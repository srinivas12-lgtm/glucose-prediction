# Updated Feature Schema Specification (Phase 3.1)

## 1. Model A — Strict Glucose-Only Baseline (`MODEL_A_FEATURES`, `1` Feature)

| Index | Feature Name | Type | Unit | Notes |
|---:|---|---|---|---|
| 0 | `cgm_mg_dl` | `float32` | `mg/dL` | Historical CGM reading (`20.0`–`600.0`; `39.6` sensor floor preserved). |

---

## 2. Model B — Fair, Leakage-Free Multi-Input Features (`MODEL_B_FEATURES`, `65` Features)

Removed vs. Phase 3: `session_has_any_insulin_log` (future leakage), `cgm_is_sensor_floor` (unfair CGM-derived feature), `insulin_sc_iu` (cross-formulation sum), `oral_agent_dose_mg` (cross-drug sum + unit conversion).

| Group | Feature Names | Count | Type / Unit | Causal Availability (`<= t`) & Policy |
|---|---|---:|---|---|
| **Common CGM** | `cgm_mg_dl` | 1 | `float32` (`mg/dL`) | Identical to Model A. |
| **Bilingual Meals** | `meal_event_flag`, `meal_food_weight_g`, `meal_weight_available_flag`, `meal_bilingual_conflict_flag` | 4 | binary / `g` | `meal_food_weight_g = 0.0` & `meal_weight_available_flag = 0` on conflicts/unitless/placeholders. No carbs inferred. |
| **CSII Pump & IV Insulin** | `csii_bolus_novolin_r_iu`, `csii_bolus_present_flag`, `csii_bolus_confirmed_zero_flag`, `csii_basal_novolin_r_iu_per_h`, `csii_basal_present_flag`, `csii_basal_confirmed_zero_flag`, `insulin_suspend_flag`, `insulin_iv_novolin_r_iu`, `insulin_iv_present_flag` | 9 | `IU`, `IU/h`, binary | Separate bolus/basal/IV routes; confirmed `0` distinct from missing; stray header excluded. |
| **Subcutaneous Insulin (Per Formulation)** | `insulin_sc_<formulation>_iu`, `insulin_sc_<formulation>_present_flag` for each of the `14` verified formulations (`novolin_r`, `humulin_r`, `gansulin_r`, `insulin_aspart`, `insulin_glulisine`, `novolin_30r`, `novolin_50r`, `humulin_70_30`, `gansulin_40r`, `scilin_m30`, `insulin_aspart_70_30`, `insulin_glargine`, `insulin_detemir`, `insulin_degludec`) | 28 | `float32` (`IU`) & binary | Never summed across formulations; unknown formulations excluded from numeric inputs. |
| **Non-Insulin Agents (Single `mg` Unit)** | `med_<agent>_mg`, `med_<agent>_present_flag` for `acarbose`, `canagliflozin`, `dapagliflozin`, `gliclazide`, `glimepiride`, `gliquidone`, `liraglutide`, `pioglitazone`, `repaglinide` | 18 | `float32` (`mg`) & binary | Consistent `mg` unit across all raw observations; never summed across agents. |
| **Non-Insulin Agents (Mixed/Typo Unit — Binary Identity Only)** | `med_empagliflozin_present_flag`, `med_linagliptin_present_flag`, `med_metformin_present_flag`, `med_sitagliptin_present_flag`, `med_voglibose_present_flag` | 5 | binary (`0/1`) | Identity reliable; numeric doses excluded due to `g`/`mg` unit inconsistency/typos. |
| **Total Model B Features** | | **65** | | All strictly causal at `timestamp <= anchor_t` (see real-time caveat in `FEATURE_LEAKAGE_AUDIT.md`). |

---

## 3. Shared Target Schema (`y`, Shape `(N, 2)`)

Unchanged from Phase 3:
- `y[:, 0]`: `target_30m_mg_dl` (`anchor_timestamp + 30 min ± 0.5 min`, same `segment_id`)
- `y[:, 1]`: `target_60m_mg_dl` (`anchor_timestamp + 60 min ± 0.5 min`, same `segment_id`)
