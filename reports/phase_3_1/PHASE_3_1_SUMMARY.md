# Phase 3.1 Summary — Data Integrity & Feature Leakage Corrections

**Baseline Phase 3 Commit:** `e292395414edecd88399725b8f9119a2ed9513a2`  
**Scope:** Focused correction of feature leakage, Model A/B fairness, insulin formulation preservation, oral medication identity/unit preservation, bilingual meal parsing, regression tests, and dataset regeneration. No model training or Phase 4 work was performed.

---

## 1. Corrections Applied

1. **Removed future-derived session feature:** Removed `session_has_any_insulin_log` from `MODEL_B_FEATURES` (retained solely in retrospective cohort metadata for matched-cohort selection).
2. **Removed unfair CGM-derived feature:** Removed `cgm_is_sensor_floor` from `MODEL_B_FEATURES` so Model A and Model B share identical common CGM inputs (`cgm_mg_dl` only), while retaining `cgm_is_sensor_floor` in metadata/cleaning quality logs.
3. **Preserved insulin formulation identity & route:** Updated [insulin_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/insulin_parser.py) and `InsulinEvent` ([schema.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/schema.py)) to emit separate per-formulation records (`insulin_type`, `insulin_route`) across `14` verified `s.c.` formulations, `csii_bolus`, `csii_basal`, and `iv` without summing across formulations.
4. **Preserved oral medication identity & original units:** Updated [medication_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/medication_parser.py) and `MedicationEvent` to emit separate per-agent records with untouched original units (`g` vs `mg`), never summing across drugs or converting `g` to `mg`, and excluding mixed-unit/typo numeric doses (`empagliflozin`, `linagliptin`, `metformin`, `sitagliptin`, `voglibose`, and fixed-dose combination `sitagliptinphosphate/metforminhydrochloride`) from numerical Model B features.
5. **Independent bilingual meal parsing:** Updated [meal_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/meal_parser.py) to parse English (`Dietary intake`) and Chinese (`饮食` / `进食量`) independently, covering Cases A–E (`zh_only_valid`, `en_only_valid`, `bilingual_aligned`, `bilingual_conflict`, `both_placeholder_missing`) and excluding `83` conflicted weights from `meal_food_weight_g`.

---

## 2. Files Modified & Created

- **Code Modified:** [schema.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/schema.py), [insulin_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/insulin_parser.py), [medication_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/medication_parser.py), [meal_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/meal_parser.py), [model_a.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/features/model_a.py), [model_b.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/features/model_b.py)
- **Tests Modified / Created:** [test_phase3_components.py](file:///d:/OneDrive/Desktop/glucose%20prediction/tests/unit/test_phase3_components.py), [test_phase3_1_regressions.py](file:///d:/OneDrive/Desktop/glucose%20prediction/tests/unit/test_phase3_1_regressions.py)
- **Reports Created (`reports/phase_3_1/`):** `PHASE_3_1_SUMMARY.md`, `FEATURE_LEAKAGE_AUDIT.md`, `INSULIN_REPRESENTATION_REPORT.md`, `MEDICATION_REPRESENTATION_REPORT.md`, `BILINGUAL_MEAL_PARSING_REPORT.md`, `UPDATED_FEATURE_SCHEMA.md`, `UPDATED_SEQUENCE_REPORT.md`, `UNRESOLVED_ISSUES.md` (plus updated `reports/phase_3/` files).

---

## 3. Before vs. After Dataset & Test Summary

| Metric | Phase 3 (`e292395`) | Phase 3.1 (Current) |
|---|---|---|
| Model A features (`X` channels) | `1` (`cgm_mg_dl`) | `1` (`cgm_mg_dl`) |
| Model B features (`X` channels) | `19` (incl. `session_has_any_insulin_log`, `cgm_is_sensor_floor`, summed `s.c.`/`oral`) | **`65`** (leakage-free, formulation- & agent-separated) |
| `model_a_full` tensor shape | `(125580, 16, 1)` | `(125580, 16, 1)` |
| `model_a_matched` tensor shape | `(72592, 16, 1)` | `(72592, 16, 1)` |
| `model_b_matched` tensor shape | `(72592, 16, 19)` | **`(72592, 16, 65)`** |
| Patient split overlap | `0` | `0` |
| Automated test suite (`pytest tests/ -v`) | `15 passed` | **`19 passed in 17.69s`** |
