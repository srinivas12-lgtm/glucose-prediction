# Feature Leakage & Fairness Audit (Phase 3.1)

## 1. Feature Availability Policy

Every predictive feature entering `X` tensors must satisfy:
`feature_information_timestamp <= prediction_timestamp` (anchor timestamp `t`)

- **Important real-time availability caveat:** In this retrospective research dataset (`ShanghaiT1DM` / `ShanghaiT2DM`), meal, insulin, and oral medication entries are aligned to 15-minute CGM timestamps in clinical logs. A recorded event timestamp does **not** prove the entry was available in real time to a live forecasting app at that exact instant (manual dietary logs can be entered retrospectively). Therefore, Model B results must be interpreted strictly as retrospective research experiments rather than real-time clinical performance. No record-availability timestamps were invented.

---

## 2. Features Removed from Model B Predictive Inputs

| Removed Feature | Reason for Removal | Current Location |
|---|---|---|
| `session_has_any_insulin_log` | **Future-data leakage:** Computed over the entire session (`min..max` timestamp); exposes future insulin administration at early timestamps. | `MODEL_B_METADATA_COLS` (retrospective cohort selection only; explicitly blocked by `FORBIDDEN_MODEL_B_FEATURES`). |
| `cgm_is_sensor_floor` | **Unfair Model A vs B comparison:** CGM-derived indicator absent from Model A. | `MODEL_A_METADATA_COLS` / `MODEL_B_METADATA_COLS` & `cgm_status` (sensor-floor `39.6 mg/dL` readings preserved). |
| `insulin_sc_iu` | **Lossy cross-formulation aggregation:** Summed distinct short-, rapid-, premixed-, and long-acting formulations. | Replaced by 14 separate formulation dose + presence pairs. |
| `oral_agent_dose_mg` | **Lossy cross-drug aggregation & unit conversion:** Summed distinct drugs and converted `g` to `mg` despite unit typos. | Replaced by 9 single-unit `mg` dose + presence pairs & 5 mixed-unit identity flags. |

---

## 3. Complete Model B Feature Audit (`65` Predictive Features + Metadata)

| Feature Group / Name | Source | Available at Prediction Time (`<= t`)? | Predictive or Metadata? | Justification |
|---|---|---|---|---|
| `cgm_mg_dl` | `CGM` column | Yes (historical CGM window `<= t`) | **Predictive** (shared w/ Model A) | Primary CGM input; identical to Model A. |
| `meal_event_flag`, `meal_food_weight_g`, `meal_weight_available_flag`, `meal_bilingual_conflict_flag` | `Dietary intake` + `饮食`/`进食量` | Yes (event logged at `<= t`, w/ retrospective log caveat) | **Predictive** | Bilingual meal event indicators & non-conflicting food weights (no carbs inferred). |
| `csii_bolus_novolin_r_iu`, `csii_bolus_present_flag`, `csii_bolus_confirmed_zero_flag` | `CSII - bolus insulin` | Yes (at `<= t`) | **Predictive** | Pump bolus dose (`IU`) preserving explicit `0` vs missing. |
| `csii_basal_novolin_r_iu_per_h`, `csii_basal_present_flag`, `csii_basal_confirmed_zero_flag` | `CSII - basal insulin` / `胰岛素泵基础量` | Yes (at `<= t`) | **Predictive** | Pump basal rate (`IU/h`) preserving explicit `0` vs missing. |
| `insulin_suspend_flag` | `CSII` / `s.c.` / `i.v.` text | Yes (at `<= t`) | **Predictive** | Explicit `"temporarily suspend insulin delivery"` event. |
| `insulin_iv_novolin_r_iu`, `insulin_iv_present_flag` | `Insulin dose - i.v.` | Yes (at `<= t`) | **Predictive** | Parsed `Novolin R` IV dose (`IU`), stray header excluded. |
| `insulin_sc_<14_formulations>_iu`, `insulin_sc_<14_formulations>_present_flag` (`28` cols) | `Insulin dose - s.c.` | Yes (at `<= t`) | **Predictive** | Separate per-formulation `IU` doses & flags across the 14 verified formulations. |
| `med_<9_single_unit_agents>_mg`, `med_<9_single_unit_agents>_present_flag` (`18` cols) | `Non-insulin hypoglycemic agents` | Yes (at `<= t`) | **Predictive** | Single-unit (`mg`-only) oral/non-insulin agents; no unit conversion needed. |
| `med_<5_mixed_unit_agents>_present_flag` (`5` cols) | `Non-insulin hypoglycemic agents` | Yes (at `<= t`) | **Predictive** | Binary identity only for `empagliflozin`, `linagliptin`, `metformin`, `sitagliptin`, `voglibose` (numeric doses excluded due to `g`/`mg` ambiguity/typos). |
| `cohort`, `patient_id`, `pseudo_patient_id`, `session_id`, `pseudo_session_id`, `split`, `timestamp`, `segment_id`, `cgm_status`, `cgm_is_sensor_floor`, `session_has_any_insulin_log`, `glucose_unit`, `glucose_unit_source` | Session / pipeline metadata | N/A (some retrospective/ID) | **Metadata only** | Excluded from `X` tensors via `sequence_generator.py` & `FORBIDDEN_MODEL_B_FEATURES`. |
| `target_30m_mg_dl`, `target_60m_mg_dl` | Future `CGM` (`t+30m`, `t+60m`) | No (future targets) | **Target `y` only** | Excluded from `X` tensors (`FORBIDDEN_MODEL_B_FEATURES`). |

---

## 4. Model A vs. Model B Fair Comparison Confirmation

- **Common CGM input:** Both Model A (`X[:, :, 0]`) and Model B (`X[:, :, 0]`) receive the exact same `cgm_mg_dl` sequence values (`np.allclose` verified in regression tests).
- **Model A:** Contains `0` event features and `0` CGM-derived auxiliary flags (`1` feature total).
- **Model B:** Adds only causal (`<= t`), un-aggregated event-derived features (`64` additional event features = `65` total).
- **Metadata & target isolation:** Verified programmatically that no metadata column, retrospective flag, or future target enters `X` tensors.
