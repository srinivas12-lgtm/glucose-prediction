# Phase 2.1 — Dataset Inspection Corrections & Verification Report

**Audit & Correction Date:** 2026-12-02  
**Baseline Commit Reviewed:** `e3641a1` (`Phase 2: dataset inspection, feasibility analysis, reports, visualizations, and tests`)  
**Scope:** Verification and correction of Phase 2 findings, inspection script/tests, and documentation consistency against raw source files (`data/raw/`). No Phase 3 preprocessing or modeling was performed.

---

## 1. Files Inspected

- **Git & Audit State:** `git status`, `git log`, [PHASE_1_AUDIT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PHASE_1_AUDIT.md)
- **Project Specifications:** [PRD.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PRD.md), [ARCHITECTURE.md](file:///d:/OneDrive/Desktop/glucose%20prediction/ARCHITECTURE.md), [DESIGN.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DESIGN.md)
- **Phase 2 Deliverables:** [DATASETS.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DATASETS.md), [DATASET_INSPECTION.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/DATASET_INSPECTION.md), [PHASE_2_SUMMARY.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/PHASE_2_SUMMARY.md), [FILE_INVENTORY.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/FILE_INVENTORY.csv), [PATIENT_MAPPING.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/PATIENT_MAPPING.csv), [DATA_QUALITY_REPORT.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/DATA_QUALITY_REPORT.csv), [inspect_datasets.py](file:///d:/OneDrive/Desktop/glucose%20prediction/scripts/inspect_datasets.py), [test_dataset_inspection.py](file:///d:/OneDrive/Desktop/glucose%20prediction/tests/unit/test_dataset_inspection.py)
- **Source of Truth (Read-Only):** All `125` raw session files (`data/raw/Shanghai_T1DM/`, `data/raw/Shanghai_T2DM/`), `1` `.DS_Store`, and both summary workbooks (`Shanghai_T1DM_Summary.xlsx`, `Shanghai_T2DM_Summary.xlsx`).

---

## 2. Errors & Inconsistencies Discovered

1. **Inaccurate sensor-swap jitter placement:** Phase 2 reports previously stated the `13` sub-second jitter intervals (`899.985s`–`899.995s`) occurred *"following a sensor swap"*. Independent inspection of rows `739`–`761` in `T2_P030_V0` proved those `13` jitter intervals occur **on the exact 13 missing-CGM placeholder rows (`741`–`753`, Excel rows `743`–`755`) during the sensor-swap window** (`09:28:59.985` to `12:28:59.925`), after which the new sensor resumes at `12:46:00.000` (`17.001` min step) on exact `900.000s` (`15.000` min) intervals.
2. **Confirmed zero insulin doses not separated from positive numeric doses:** `scripts/inspect_datasets.py` and Phase 2 reports previously grouped all numeric CSII entries together (`221` T1DM bolus, `385` T1DM basal, `554` T2DM bolus, `1,087` T2DM basal) without separating explicit `0` doses (`4` T1DM bolus, `13` T1DM basal, `19` T2DM bolus, `4` T2DM basal).
3. **Chinese vs. English meal placeholder mismatch undocumented:** Phase 2 reported `880` meal placeholders (`135` T1DM + `745` T2DM) from the English column without noting that Chinese `饮食` has `877` `'未记录'` entries (`3` T2DM rows have `'data not available'` in English with `NaN` in Chinese).
4. **Stray `Insulin dose - i.v.` header string counted in `insulin_iv_rows`:** `scripts/inspect_datasets.py` counted `10` non-null `i.v.` rows in T2DM without subtracting the `1` stray header string `'CSII - basal insulin (Novolin R, IU / H)'`.
5. **Outdated 5-minute / 120-minute / 24-step assumptions in planning docs:** `PRD.md` (§12, §20), `ARCHITECTURE.md` (§10), and `DESIGN.md` (§4, §10, §13, §22) still used 5-minute sampling and `lookback_minutes: 120` (= `24` timesteps) examples.
6. **Model A definition ambiguity:** Phase 2 summary suggested including known calendar time features inside Model A, blurring strict glucose-only vs. CGM + calendar time experiments.
7. **Inventory & sampling terminology clarity:** Needed explicit separation between raw dataset files (`125`), summary workbooks (`2`), OS metadata (`.DS_Store`), and excluded `__MACOSX` files (`126`), plus explicit distinction between nominal `15`-minute sampling, exact `900.000s` intervals, sub-second jitter, and longer gaps. Also `01_sampling_interval_distribution.png` labeled the `15`-min bar `"15 min (Nominal)"` even though it bins `±0.1` min (capturing both `128,020` exact and `13` sub-second jitter intervals).
8. **License label formatting:** `DATASETS.md` used `SOURCE NOT VERIFIED` instead of `SOURCE / LICENSE NOT VERIFIED`.

---

## 3. Corrections Made

- **[scripts/inspect_datasets.py](file:///d:/OneDrive/Desktop/glucose%20prediction/scripts/inspect_datasets.py):**
  - Updated `calculate_sampling_stats()` to report `exact_mode_interval_count` and `subsecond_jitter_count` separately from `gap_count_gt_mode`.
  - Updated `count_numeric_and_nonnumeric()` to return `(positive_count, zero_count, non_numeric_count)` so confirmed `0` doses are tracked explicitly.
  - Added `meal_placeholder_zh_rows` and separated `insulin_iv_stray_rows` from valid `insulin_iv_rows`.
  - Updated chart `01_sampling_interval_distribution.png` x-axis label to `"15 min (±0.1 min)"`.
- **[tests/unit/test_dataset_inspection.py](file:///d:/OneDrive/Desktop/glucose%20prediction/tests/unit/test_dataset_inspection.py):**
  - Enhanced timestamp/sampling test to verify `exact_mode_interval_count`, `subsecond_jitter_count`, and `gap_count_gt_mode` on synthetic timestamps.
  - Added `test_count_numeric_and_nonnumeric_separates_confirmed_zeros` using synthetic series.
- **[PRD.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PRD.md), [ARCHITECTURE.md](file:///d:/OneDrive/Desktop/glucose%20prediction/ARCHITECTURE.md), [DESIGN.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DESIGN.md):**
  - Replaced outdated 5-minute / 120-minute / 24-timestep assumptions with the verified Phase 2 nominal 15-minute sampling context (`30 min = 2` nominal steps, `60 min = 4` nominal steps when grid-aligned) and marked `lookback_minutes` as `TBD` pending Phase 3 decisions.
- **[DATASETS.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DATASETS.md), [DATASET_INSPECTION.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/DATASET_INSPECTION.md), [PHASE_2_SUMMARY.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/PHASE_2_SUMMARY.md):**
  - Standardized terminology (`Patient`, `Session`, `CGM reading`, `Clinical measurement`, `Missing`, `Zero`).
  - Separated raw dataset files (`125`), summary workbooks (`2`), and `.DS_Store` (`1`) in inventory tables.
  - Corrected sensor-swap jitter explanation, confirmed zero insulin breakdown, T2DM 5-variant schema mapping table, Model A / Model A2 / Model B definitions and candidate cohort policies, and `SOURCE / LICENSE NOT VERIFIED` status.

---

## 4. Verified Dataset Counts

| Category | Files | Size (Bytes) | Notes |
|---|---:|---:|---|
| `Shanghai_T1DM` raw sessions | `16` (`12 .xls`, `4 .xlsx`) | `3,386,744` | Actual patient time-series files |
| `Shanghai_T2DM` raw sessions | `109` (`89 .xls`, `20 .xlsx`) | `9,483,176` | Actual patient time-series files |
| **Subtotal: Raw Patient Data** | **`125`** | **`12,869,920`** | `0` unreadable files |
| `Shanghai_T1DM_Summary.xlsx` | `1` (`.xlsx`) | `16,411` | `16 × 33` (`T1DM` sheet) |
| `Shanghai_T2DM_Summary.xlsx` | `1` (`.xlsx`) | `38,688` | `109 × 33` (`T2DM` sheet) |
| **Subtotal: Summary Workbooks** | **`2`** | **`55,099`** | Verified SHA-256 copy match |
| OS metadata (`.DS_Store`) | `1` (`(none)`) | `6,148` | Not a dataset file; ignored by loaders |
| **Total Inventoried (`data/raw/`)** | **`128`** | **`12,931,167`** | Plus `126` excluded `._*` AppleDouble files in `D:\diabetes_datasets\__MACOSX\` |

---

## 5. Verified Patient & Session Counts

| Cohort | Sessions | Unique Base Patients | Multi-Visit Patients | Summary-to-Session Match |
|---|---:|---:|---:|---:|
| T1DM | `16` | `12` | `2` (`6` sessions) | `16 / 16` (`100%`) |
| T2DM | `109` | `100` | `8` (`17` sessions) | `109 / 109` (`100%`) |
| **Total** | **`125`** | **`112`** | **`10` (`23` sessions)** | **`125 / 125` (`100%`)** |

Repeated base IDs have distinct `_<visit>_<YYYYMMDD>` suffixes and updated clinical metrics, confirming they represent separate clinical visits. Patient-disjoint splitting by `base_id` is both feasible (`112` groups) and mandatory to avoid cross-session patient leakage. T2DM outnumbers T1DM `8.33×` by patient count (`100` vs `12`) and `7.17×` by row count (`112,475` vs `15,695`).

---

## 6. Verified CGM Statistics

- **Totals:** `128,170` rows (`15,695` T1DM + `112,475` T2DM); `128,157` valid CGM readings (`15,695` T1DM + `112,462` T2DM); `13` missing CGM readings (`T2_P030_V0` rows `741`–`753`); `0` invalid or duplicate timestamps.
- **Units & Sensor Floor:** All `125` sessions are in `mg/dL` (`39.6`–`475.2` T1DM; `39.6`–`468.0` T2DM). `485` readings (`156` T1DM, `329` T2DM) sit at `39.6 mg/dL`, which is a valid sensor-floor value (`2.2 mmol/L × 18`), not missing.
- **Sampling Interval Distribution:**
  - Nominal mode & median: `15.0` min across all `125` sessions.
  - Exact `900.000s` intervals: `128,020` (`15,678` T1DM + `112,342` T2DM).
  - Sub-second jitter (`899.985s`–`899.995s`): `13` (on missing-CGM rows `741`–`753` in `T2_P030_V0`).
  - Longer gaps (`> 15.05` min): `12` across `7` sessions (`1 × 30.0` min in T1DM; `1 × 17.001`, `7 × 30.0`, `2 × 45.0`, `1 × 60.0` min across `6` T2DM sessions).
- **Recording Durations:** T1DM `89.0` / `235.0` / `245.0` / `334.5` h (min/med/mean/max); T2DM `61.5` / `304.25` / `257.75` / `334.5` h.

---

## 7. Verified Meal & Insulin Statistics

- **Meals:** `407` T1DM real meal entries (`16/16` sessions; `395` with explicit `g`/`ml` weights) and `3,063` T2DM real meal entries (`109/109` sessions; `3,042` with explicit `g`/`ml` weights). Placeholders: `135` T1DM (`'data not available'` / `'未记录'`), `745` T2DM EN (`'data not available'` / `'Data not available'`), `742` T2DM ZH (`'未记录'`). Weights represent individual food-item weights, **not** carbohydrate grams; numeric carbohydrate intake is **unavailable**.
- **Insulin (separate categories):**
  - `Insulin dose - s.c.`: `371` T1DM + `828` T2DM free-text events (`13/16` T1DM, `54/109` T2DM sessions).
  - `CSII - bolus`: T1DM `217` positive, `4` confirmed zero, `2` suspend text; T2DM `535` positive, `19` confirmed zero, `1` misplaced `'acarbose 50 mg'`.
  - `CSII - basal`: T1DM `372` positive, `13` confirmed zero, `10` suspend text; T2DM `1,083` positive, `4` confirmed zero, `2` suspend text.
  - `Insulin dose - i.v.`: `19` T1DM + `9` T2DM free-text events (`+ 1` stray header string in T2DM).
  - Combined valid insulin coverage: `16/16` T1DM and `64/109` T2DM (`80/125` sessions total, all `80` also having real meal events). Missing insulin cells (`NaN`) are never treated as confirmed zero doses.

---

## 8. Schema Inconsistencies

Confirmed all `5` T2DM column header variants across the `109` T2DM files (detailed in [DATASET_INSPECTION.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/DATASET_INSPECTION.md) §3): `103` standard files, `1` missing-comma CSII file, `2` files using `进食量` instead of `饮食`, `1` file using `胰岛素泵基础量 (Novolin R, IU / H)`, `2` files omitting units with trailing spaces (`CGM `, `CBG `, `Blood Ketone `, `CSII - bolus insulin `, `CSII - basal insulin `), and `1` `.xlsx` file with a mismatched sheet tab name.

---

## 9. Model A, Optional Model A2 & Model B Definition Corrections

- **Model A (Strict glucose-only baseline):** Historical `CGM` readings only -> `30`-min (`2` nominal steps) and `60`-min (`4` nominal steps) forecasts.
- **Optional Model A2 (CGM + known time):** Historical `CGM` + documented calendar/time features (reported separately).
- **Model B (Multi-input):** Historical `CGM` + verified meal events/weights + valid insulin/oral-agent features + justified static clinical features (no carbohydrate grams, no physical activity, `Missing` ≠ `Zero`). Candidate cohort policies (not yet selected): (1) full cohort w/ missingness indicators, (2) insulin-observed subset, (3) meal-and-insulin-observed subset.

---

## 10. Forecasting Configuration Documentation Corrections

Corrected [PRD.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PRD.md), [ARCHITECTURE.md](file:///d:/OneDrive/Desktop/glucose%20prediction/ARCHITECTURE.md), and [DESIGN.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DESIGN.md) to reflect the nominal `15`-minute sampling interval (`30 min = 2` nominal steps, `60 min = 4` nominal steps when grid-aligned) and set `lookback_minutes` to `TBD` until Phase 3 design decisions are finalized. Note: [api/routes/prediction.py](file:///d:/OneDrive/Desktop/glucose%20prediction/api/routes/prediction.py) still contains a Phase 1 placeholder check (`len(observations) < 12` = `"60 mins"`), left untouched in Phase 2.1 and flagged for Phase 3/Backend alignment.

---

## 11. Privacy & Git Checks

- `git ls-files data .env .venv` verified empty; `data/raw/`, `data/interim/`, `data/processed/`, `.env`, and `.venv/` remain excluded via `.gitignore`.
- No raw patient identifiers appear in `DATASETS.md`, `DATASET_INSPECTION.md`, `PHASE_2_SUMMARY.md`, `PATIENT_MAPPING.csv`, `DATA_QUALITY_REPORT.csv`, or `visualizations/`.
- Note: [FILE_INVENTORY.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/FILE_INVENTORY.csv) retains relative raw file paths and sheet names per Phase 2 Section 7 specification.

---

## 12. Test & Script Execution Results

- `.\.venv\Scripts\python.exe scripts/inspect_datasets.py`: **PASSED** (exit `0`; `128` inventoried files, `125` sessions, `112` unique patients, `125/125` summary matches, `6` PNGs regenerated).
- `.\.venv\Scripts\python.exe -m pytest tests/unit/test_dataset_inspection.py -v`: **PASSED** (`7 passed in 6.14s`, synthetic fixtures only).

---

## 13. Remaining Uncertainties

1. Upstream Figshare / publication URL and formal license terms remain `SOURCE / LICENSE NOT VERIFIED`.
2. Whether the `45` T2DM sessions without recorded time-series insulin received zero insulin or simply had unrecorded outpatient/PRN insulin cannot be verified from the raw workbooks alone (though summary `Hypoglycemic Agents` lists oral agents or `"none"`).
3. `12` T1DM and `21` T2DM real meal entries lack `g`/`ml` unit suffixes (`Dietary intake`) and need inspection during Phase 3 parser design.
4. `进食量` vs `饮食` semantic equivalence in the `2` T2DM files should be explicitly validated during Phase 3 adapter implementation.

---

## 14. Recommendations for Phase 3

1. Add `openpyxl`, `xlrd>=2.0.1`, `pyyaml`, `python-dotenv`, `pytest`, and `httpx` to `requirements.txt`.
2. Implement schema-normalizing adapters in `src/data/adapters/` covering all `5` T2DM header variants, sheet-index-`0` loading, `.DS_Store` filtering, `"/"` markers, and `T2DM`/`T1DM` summary header alignment.
3. Implement `base_id`-grouped train/validation/test splitting before any scaling or sequence generation.
4. Finalize lookback window length, 15-min grid alignment/gap handling, and Model B cohort/missingness policy before model training.
