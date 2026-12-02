# Oral Medication Representation Report (Phase 3.1)

## 1. Identity- & Unit-Preserving Policy

Implemented in [medication_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/medication_parser.py) and `MedicationEvent` ([schema.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/schema.py)):
- Multi-drug entries (e.g., `"acarbose 50 mg, metformin 0.5 g"`) are split into separate `MedicationEvent` records — **never** summed across agents.
- Original `dose_value` and `dose_unit` (`mg` vs `g`) are preserved untouched — **no** unit conversions are performed.
- **Exclusion of mixed-unit / probable-typo numeric doses from Model B:** Raw inspection revealed `empagliflozin 10 g` (`13` rows), `voglibose 0.2 g` / `0.4 g` (`108` rows vs `0.2 mg` / `100 mg`), `linagliptin 0.1 g` (`13` rows vs `5 mg`), `sitagliptin 0.1 g` (`9` rows vs `50/100 mg`), and mixed `metformin` (`0.1`–`1 g` vs `50`–`850 mg`), plus fixed-dose combination `sitagliptinphosphate/metforminhydrochloride tablets 50 mg / 500 mg` (`22` rows). Numeric doses for these ambiguous/mixed-unit medications are excluded from Model B (retaining binary `med_<name>_present_flag` for the 5 single agents and full raw records in `medication_events.csv`).

---

## 2. Verified Medication Event Breakdown (`3,174` Component Events Across `2,315` Rows)

| Cohort | Medication (`medication_name`) | Original Unit(s) | Event Status | Event Count | Model B Representation |
|---|---|---|---|---:|---|
| `T1DM` | `acarbose` | `mg` | `parsed_dose` | 47 | `med_acarbose_mg` + `med_acarbose_present_flag` |
| `T1DM` | `voglibose` | `mg` | `parsed_dose` | 97 | `med_voglibose_present_flag` (numeric excluded: mixed w/ T2DM `g`) |
| `T2DM` | `acarbose` | `mg` | `parsed_dose` | 971 | `med_acarbose_mg` + `med_acarbose_present_flag` |
| `T2DM` | `canagliflozin` | `mg` | `parsed_dose` | 13 | `med_canagliflozin_mg` + `med_canagliflozin_present_flag` |
| `T2DM` | `dapagliflozin` | `mg` | `parsed_dose` | 92 | `med_dapagliflozin_mg` + `med_dapagliflozin_present_flag` |
| `T2DM` | `gliclazide` | `mg` | `parsed_dose` | 236 | `med_gliclazide_mg` + `med_gliclazide_present_flag` |
| `T2DM` | `glimepiride` | `mg` | `parsed_dose` | 37 | `med_glimepiride_mg` + `med_glimepiride_present_flag` |
| `T2DM` | `gliquidone` | `mg` | `parsed_dose` | 7 | `med_gliquidone_mg` + `med_gliquidone_present_flag` |
| `T2DM` | `liraglutide` *(injectable GLP-1 RA)* | `mg` | `parsed_dose` | 52 | `med_liraglutide_mg` + `med_liraglutide_present_flag` |
| `T2DM` | `pioglitazone` | `mg` | `parsed_dose` | 36 | `med_pioglitazone_mg` + `med_pioglitazone_present_flag` |
| `T2DM` | `repaglinide` | `mg` | `parsed_dose` | 108 | `med_repaglinide_mg` + `med_repaglinide_present_flag` |
| `T2DM` | `empagliflozin` | `g` *(probable `mg` typo)* | `parsed_dose` | 13 | `med_empagliflozin_present_flag` only |
| `T2DM` | `linagliptin` | `g` (`13`), `mg` (`8`) | `parsed_dose` | 21 | `med_linagliptin_present_flag` only |
| `T2DM` | `metformin` | `g` (`655`), `mg` (`493`) | `parsed_dose` | 1,148 | `med_metformin_present_flag` only |
| `T2DM` | `sitagliptin` | `g` (`9`), `mg` (`127`) | `parsed_dose` | 136 | `med_sitagliptin_present_flag` only |
| `T2DM` | `voglibose` | `g` (`108`), `mg` (`104`) | `parsed_dose` | 212 | `med_voglibose_present_flag` only |
| `T2DM` | `sitagliptinphosphate/metforminhydrochloride` | `NaN` | `ambiguous_combination` | 22 | `med_ambiguous_or_unknown_flag` (traceability only; excluded from Model B) |
