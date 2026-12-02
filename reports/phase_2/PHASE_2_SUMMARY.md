# Phase 2 Summary — Dataset Acquisition, Inspection & Feasibility Analysis

> **Updated in Phase 2.1:** Synchronized counts, sensor-swap jitter placement, confirmed zero insulin doses, Model A / A2 / B definitions, and `SOURCE / LICENSE NOT VERIFIED` status.

## 1. What Was Inspected
- Project docs and scripts ([PRD.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PRD.md), [ARCHITECTURE.md](file:///d:/OneDrive/Desktop/glucose%20prediction/ARCHITECTURE.md), [DESIGN.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DESIGN.md), [PHASE_1_AUDIT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PHASE_1_AUDIT.md), [DATASETS.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DATASETS.md), [scripts/inspect_datasets.py](file:///d:/OneDrive/Desktop/glucose%20prediction/scripts/inspect_datasets.py)).
- `D:\diabetes_datasets` (source archive) and all `128` files under `data/raw/`.

## 2. What Was Discovered
- `D:\diabetes_datasets\__MACOSX\` contains only AppleDouble (`._*`) metadata; the `125` actual raw Excel session files were already in `data/raw/Shanghai_T1DM/` (`16` Excel + `1` `.DS_Store`) and `data/raw/Shanghai_T2DM/` (`109` Excel).
- `Shanghai_T1DM_Summary.xlsx` and `Shanghai_T2DM_Summary.xlsx` were copied and SHA-256 verified into `data/raw/`.
- Nominal CGM sampling across all `125` sessions is **15 minutes** (not 5 minutes).
- In `T2_P030_V0`, the `13` missing CGM readings and `13` sub-second jitter intervals (`899.985s`–`899.995s`) occur on the **same 13 sensor-swap placeholder rows** (`741`–`753`), after which the new sensor resumes at `12:46:00.000` on exact `900.000s` intervals.

## 3. What Was Copied
- `Shanghai_T1DM_Summary.xlsx` (`16,411` bytes, SHA-256 `BB77B56B762397EEB32DD892D35E0A6C28939BA3AA4B11FCAA5607E26EA62D00`).
- `Shanghai_T2DM_Summary.xlsx` (`38,688` bytes, SHA-256 `5D2C8CC9AB5477910D69BF1ADA30DB12EFFB542D536706345FE3A74468A2FA16`).
- Both verified gitignored; `126` `._*` AppleDouble files, `note.txt`, and `data_analysis.ipynb` excluded.

## 4. File Counts
- **Raw patient session files:** `125` (`16` T1DM = `12 .xls` + `4 .xlsx`, `3,386,744` bytes; `109` T2DM = `89 .xls` + `20 .xlsx`, `9,483,176` bytes).
- **Summary clinical workbooks:** `2` (`.xlsx`, `55,099` bytes).
- **OS metadata (non-dataset):** `1` `.DS_Store` (`6,148` bytes in `Shanghai_T1DM/`).
- **Total inventoried:** `128` files (`12,931,167` bytes).

## 5. CGM Availability
- `125 / 125` sessions (`112` unique patients: `12` T1DM, `100` T2DM) contain `128,157` valid `mg/dL` CGM readings (`15,695` T1DM + `112,462` T2DM) across `128,170` rows (`13` missing in `T2_P030_V0`; `0` invalid/duplicate timestamps; `485` valid sensor-floor readings at `39.6 mg/dL`).
- Nominal interval: `15.0` min (`128,020` exact `900.000s`, `13` sub-second jitter, `12` longer gaps `17.001`–`60.0` min across `7` sessions).
- Session durations: `89.0`–`334.5` hours (T1DM); `61.5`–`334.5` hours (T2DM).

## 6. Additional Input Availability
- **Available on CGM timestamps:** Real meal descriptions + item weights (`125/125` sessions: `407` T1DM + `3,063` T2DM), `s.c.` insulin (`67/125`), `CSII bolus` (`45/125` numeric, including `23` explicit `0`s), `CSII basal` (`44/125` numeric, including `17` explicit `0`s), `i.v.` insulin (`10/125` valid), oral agents (`100/125`), `CBG` spot checks (`108/125`), `Blood Ketone` (`13/125`).
- **Static / clinical visit fields (summary workbooks):** `125/125` exact stem match.
- **Unavailable:** Numeric carbohydrate grams, physical activity / exercise, sleep, heart rate, stress.

## 7. Data Quality Issues
- `5` T2DM column header variants (including `进食量`, `胰岛素泵基础量 (Novolin R, IU / H)`, omitted units/commas) and `1` mismatched sheet tab name.
- `880` English meal placeholders (`"data not available"` / `"Data not available"`) and `877` Chinese placeholders (`"未记录"`).
- `14` `"temporarily suspend insulin delivery"` cells (`2` bolus, `12` basal), `1` misplaced `"acarbose 50 mg"` in `CSII - bolus`, `1` stray header string in `Insulin dose - i.v.`, and `"/"` missing markers in summary workbooks.

## 8. Model A (Strict Glucose-Only) & Optional Model A2 Feasibility
- **Model A (CGM only):** **High feasibility** across all `112` patients / `125` sessions (`30` min = `2` nominal steps, `60` min = `4` nominal steps when grid-aligned; no meals, insulin, static, or calendar features).
- **Optional Model A2 (CGM + known calendar/time):** **High feasibility**, must be evaluated separately from strict Model A.

## 9. Model B (Multi-Input) Feasibility
- **Moderate / Conditional feasibility:** Meals and medication/insulin fields share the CGM timestamps, but carbohydrate grams and physical activity are unavailable, free-text fields require parsing, and `45/109` T2DM sessions have missing insulin records (`Missing` ≠ confirmed `Zero`). Three candidate cohort policies are documented for Phase 3 selection (full cohort w/ missingness masks; insulin-observed subset; meal+insulin subset).

## 10. Important Limitations
- 15-min nominal sampling, missing carbohydrate grams and activity, `10` multi-session patients (`23` sessions) requiring `base_id`-grouped splits, `8.33×` T2DM-over-T1DM patient imbalance, and `SOURCE / LICENSE NOT VERIFIED` status.

## 11. Recommended Next Steps (Phase 3 — Not Started)
1. Update `requirements.txt` with `openpyxl`, `xlrd>=2.0.1`, `pyyaml`, `python-dotenv`, `pytest`, `httpx`.
2. Build schema-normalizing adapters in `src/data/adapters/` and patient-disjoint (`base_id`) splitting.
3. Finalize Phase 3 lookback length, gap-handling policy, and Model B cohort policy on comparable populations.

## 12. Unresolved Questions
1. Which Model B cohort policy (full cohort w/ missingness indicators vs. `80`-session insulin-observed subset) should be primary?
2. Should T1DM and T2DM be modeled jointly (stratified evaluation) or separately?
3. What aligned lookback window length should be selected in Phase 3?
4. Upstream publication URL and formal license terms remain `SOURCE / LICENSE NOT VERIFIED`.

---

## Verification Results
- `.\.venv\Scripts\python.exe scripts/inspect_datasets.py`: exited `0` (`128` inventoried files, `125` sessions, `112` patients, `125/125` summary matches).
- `.\.venv\Scripts\python.exe -m pytest tests/unit/test_dataset_inspection.py -v`: `7 passed in 6.14s` (synthetic fixtures only).
