# Phase 2 — Detailed Dataset Inspection & Feasibility Report

**Inspection Script:** [inspect_datasets.py](file:///d:/OneDrive/Desktop/glucose%20prediction/scripts/inspect_datasets.py)  
**Supporting Artifacts:** [FILE_INVENTORY.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/FILE_INVENTORY.csv) · [PATIENT_MAPPING.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/PATIENT_MAPPING.csv) · [DATA_QUALITY_REPORT.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/DATA_QUALITY_REPORT.csv)  
**Privacy Policy:** All patient/session references in this report use pseudonymous IDs (`T1_P01_V0`, `T2_P001_V0`, etc.).  
**Source & License Status:** `SOURCE / LICENSE NOT VERIFIED` (verify upstream terms before redistribution).

---

## Terminology Conventions

- **Patient:** Unique base patient (`base_id`).
- **Session:** Individual recording file (`<base_id>_<visit_index>_<YYYYMMDD>.xls[x]`).
- **CGM reading:** Timestamped continuous sensor glucose measurement (`CGM`, `mg/dL`).
- **Clinical measurement:** Laboratory or spot-check measurement (`CBG`, summary FPG/2h-PPG, HbA1c, etc.).
- **Missing:** No usable value recorded (`NaN`, `"/"`, `"data not available"`, `"未记录"`).
- **Zero:** Explicitly recorded numerical `0` / `0.0`.

---

## 1. Summary Excel Workbook Verification

Independent inspection of `data/raw/Shanghai_T1DM_Summary.xlsx` and `data/raw/Shanghai_T2DM_Summary.xlsx` confirms:

| Property | `Shanghai_T1DM_Summary.xlsx` | `Shanghai_T2DM_Summary.xlsx` |
|---|---|---|
| Sheet Name | `T1DM` | `T2DM` |
| Dimensions | `16` rows × `33` columns | `109` rows × `33` columns |
| Distinct `Patient Number` | `16` | `109` |
| Distinct Base Patients | `12` (`2` patients × `3` visits = `6` rows) | `100` (`8` patients with `2`–`3` visits = `17` rows) |
| Duplicate Rows | `0` | `0` |
| Native `NaN` Cells | `0` | `0` |
| Missing Marker (`"/"`) | `11` lab columns (up to `6/16` = `37.5%`) | `16` lab columns (up to `55/109` = `50.5%`) |
| Exact Match to Raw Stems | `16 / 16` (`100%`) | `109 / 109` (`100%`) |

- **Header differences between cohorts:** `Duration of Diabetes  (years)` vs `Duration of diabetes (years)`; `2-hour Postprandial Insulin (pmol/L)` vs `2-hour Postprandial insulin (pmol/L)`.
- **Repeated base IDs:** Inspection of visit indices (`_0_`, `_1_`, `_2_`), date tags, and changing clinical values (e.g., HbA1c) confirms repeated base IDs represent distinct clinical visits/sessions rather than duplicate rows.
- **Safe joinability:** Every `Patient Number` matches a raw session filename stem 1-to-1 (`125 / 125`), allowing deterministic linking of static baseline / clinical visit attributes to sessions (never treated as continuous time-varying signals).

![Summary Workbook Missingness](visualizations/06_summary_workbook_missingness.png)

---

## 2. Raw File Inventory Overview

Total inventoried files under `data/raw/`: **128 files** (`12,931,167` bytes), separated into:

| File Group | Category | Extension | Classification | File Count | Total Size (Bytes) |
|---|---|---|---|---:|---:|
| Raw patient sessions | `T1DM` | `.xls` | `patient_timeseries` | 12 | 3,252,736 |
| Raw patient sessions | `T1DM` | `.xlsx` | `patient_timeseries` | 4 | 134,008 |
| Raw patient sessions | `T2DM` | `.xls` | `patient_timeseries` | 89 | 8,894,464 |
| Raw patient sessions | `T2DM` | `.xlsx` | `patient_timeseries` | 20 | 588,712 |
| **Subtotal — Raw Datasets** | | | | **125** | **12,869,920** |
| Summary workbooks | `T1DM` | `.xlsx` | `summary_clinical` | 1 | 16,411 |
| Summary workbooks | `T2DM` | `.xlsx` | `summary_clinical` | 1 | 38,688 |
| **Subtotal — Summary Workbooks** | | | | **2** | **55,099** |
| OS metadata (excluded from datasets) | `T1DM` | `(none)` | `metadata` (`.DS_Store`) | 1 | 6,148 |
| **Total Inventoried in `data/raw/`** | | | | **128** | **12,931,167** |

- `126` macOS AppleDouble (`._*`, `210`–`344` bytes) metadata files in `D:\diabetes_datasets\__MACOSX\` were excluded during acquisition.
- **Unreadable files:** `0`. One T2DM `.xlsx` file has a sheet tab name matching another session (`sheet_matches_filename = False`), so loaders must read sheet index `0`.

---

## 3. T2DM & T1DM Schema Comparison Table

All `125` raw session files have `11` columns in the same positional order. `T1DM` (`16` files) uses 1 uniform header set; `T2DM` (`109` files) has **5 distinct header variants**:

| Original Header Variant | Proposed Normalized Header | Data Type | Unit | Files Count (of 125) | Ambiguity / Unresolved Mapping |
|---|---|---|---|---:|---|
| `Date` | `timestamp` | `datetime64` | timestamp | 125 | None (`0` invalid timestamps) |
| `CGM (mg / dl)` | `cgm` | `float64` | `mg/dL` | 123 | None |
| `CGM ` | `cgm` | `float64` | `mg/dL` (verified by range `39.6`–`468.0`) | 2 | Trailing space & missing unit suffix in header |
| `CBG (mg / dl)` | `cbg` | `float64` | `mg/dL` | 123 | None |
| `CBG ` | `cbg` | `float64` | `mg/dL` (inferred from clinical values) | 2 | Trailing space & missing unit suffix in header |
| `Blood Ketone (mmol / L)` | `blood_ketone` | `float64` | `mmol/L` | 123 | None |
| `Blood Ketone ` | `blood_ketone` | `float64` | `mmol/L` (inferred) | 2 | Trailing space & missing unit suffix in header |
| `Dietary intake` | `dietary_intake` | `string` | food weight (`g`/`ml`) | 125 | Unstructured dish lists; placeholders `"data not available"` / `"Data not available"` |
| `饮食` | `dietary_intake_zh` | `string` | food weight (`g`/`ml`) | 123 | Literal Chinese: "diet"; `"未记录"` = "not recorded" |
| `进食量` | `dietary_intake_zh` | `string` | food weight (`g`/`ml`) | 2 | Literal Chinese: "food intake amount" (confidence: high; content parallels `Dietary intake`, needs explicit review before merging with `饮食`) |
| `Insulin dose - s.c.` | `insulin_sc` | `string` | `IU` (in text) | 125 | Free-text regimen + dose (occasional multi-drug rows) |
| `Non-insulin hypoglycemic agents` | `non_insulin_agents` | `string` | `mg` / `g` (in text) | 125 | Free-text drug + dose |
| `CSII - bolus insulin (Novolin R, IU)` | `csii_bolus` | `float64` + notes | `IU` | 122 | Contains 3 non-numeric strings (`"temporarily suspend insulin delivery"`, `"acarbose 50 mg"`) |
| `CSII - bolus insulin (Novolin R  IU)` | `csii_bolus` | `float64` | `IU` | 1 | Missing comma before unit |
| `CSII - bolus insulin ` | `csii_bolus` | `float64` | `IU` (unit omitted in header) | 2 | Drug & unit omitted in header; confirm unit equivalence in Phase 3 |
| `CSII - basal insulin (Novolin R, IU / H)` | `csii_basal` | `float64` + notes | `IU/h` | 121 | Contains `"temporarily suspend insulin delivery"` |
| `CSII - basal insulin (Novolin R  IU / H)` | `csii_basal` | `float64` | `IU/h` | 1 | Missing comma before unit |
| `CSII - basal insulin ` | `csii_basal` | `float64` | `IU/h` (unit omitted in header) | 2 | Drug & unit omitted in header |
| `胰岛素泵基础量 (Novolin R, IU / H)` | `csii_basal` | `float64` + notes | `IU/h` | 1 | Literal Chinese: "insulin pump basal rate (Novolin R, IU/H)" (confidence: high) |
| `Insulin dose - i.v.` | `insulin_iv` | `string` | `IU` / `ml` (in text) | 125 | Contains 1 stray header string `'CSII - basal insulin (Novolin R, IU / H)'` in `T2DM` |

---

## 4. Raw CGM Time-Series Analysis

| Metric | ShanghaiT1DM (16 sessions / 12 patients) | ShanghaiT2DM (109 sessions / 100 patients) | Combined |
|---|---:|---:|---:|
| Total Rows | `15,695` | `112,475` | `128,170` |
| Valid CGM Readings (`mg/dL`) | `15,695` | `112,462` | `128,157` |
| Missing CGM Readings | `0` (`0.00%`) | `13` (`0.01%`, rows `741`–`753` in `T2_P030_V0`) | `13` (`0.01%`) |
| Non-Numeric / `<= 0` CGM Readings | `0` / `0` | `0` / `0` | `0` / `0` |
| Observations per Session (Min / Med / Max) | `357` / `940` / `1,339` | `247` / `1,218` / `1,339` | `247` / `1,158` / `1,339` |
| Duration Hours (Min / Med / Mean / Max) | `89.0` / `235.0` / `245.0` / `334.5` | `61.5` / `304.25` / `257.75` / `334.5` | `61.5`–`334.5` |
| Invalid / Duplicate Timestamps | `0` / `0` | `0` / `0` | `0` / `0` |
| Nominal Sampling Interval (Mode & Median) | `15.0` min | `15.0` min | `15.0` min |
| Exact `900.000s` (`15.0` min) Intervals | `15,678 / 15,679` | `112,342 / 112,366` | `128,020 / 128,045` |
| Sub-Second Timestamp Jitter (`899.985s`–`899.995s`) | `0` | `13` (on the `13` missing-CGM rows `741`–`753` in `T2_P030_V0`) | `13` |
| Longer Gaps (`> 15.05` min) | `1` gap (`30.0` min in `1` session) | `11` gaps across `6` sessions (`17.001`, `30.0`×`7`, `45.0`×`2`, `60.0` min) | `12` gaps across `7` sessions |
| CGM Min / Median / Mean / Max (`mg/dL`) | `39.6` / `156.6` / `164.75` / `475.2` | `39.6` / `129.6` / `140.16` / `468.0` | `39.6`–`475.2` |
| Sensor Floor Readings (`39.6 mg/dL`) | `156` (`0.99%`) | `329` (`0.29%`) | `485` (`0.38%`) |

### Verified Sensor-Swap & Sampling Findings
- **All 125 sessions use `mg/dL`:** Per-session CGM minimums (`39.6`–`131.4 mg/dL`) and maximums (`167.4`–`475.2 mg/dL`) confirm consistent `mg/dL` units across all files, including the 2 sessions lacking unit suffixes in their column headers.
- **`39.6 mg/dL` (`2.2 mmol/L × 18`) is a valid sensor-floor observation**, not a missing-value code.
- **Sensor-swap gap & jitter (`T2_P030_V0`):** Rows `741`–`753` (Excel rows `743`–`755`, matching `note.txt`) have missing (`NaN`) CGM values between `2021-06-03 09:14:00` and `12:46:00`, and those exact 13 placeholder timestamps carry sub-second Excel serial-date drift (`899.985s`–`899.995s`). The new sensor resumes at `12:46:00.000` (after a `1020.075s` = `17.001` min step) and immediately returns to exact `900.000s` (`15.000` min) intervals.
- **Glucose measurement distinction:** `CGM` (`128,157` readings), `CBG` (`4,019` spot clinical measurements), and summary `Fasting` / `2-hour Postprandial` plasma glucose (`125` visit records) are distinct modalities and must never be combined as equivalent series.

![Sampling Interval Distribution](visualizations/01_sampling_interval_distribution.png)
![Recording Duration Distribution](visualizations/02_recording_duration_distribution.png)
![CGM Distribution](visualizations/03_cgm_distribution_t1dm_vs_t2dm.png)
![Sample Patient Traces](visualizations/05_sample_patient_traces.png)

---

## 5. Meal, Insulin, and Additional Variable Availability

### 5.1 Meal Data
- **Real meal events:** `407` T1DM rows (`16/16` sessions) and `3,063` T2DM rows (`109/109` sessions) = `3,470` events total. English (`Dietary intake`) and Chinese (`饮食`/`进食量`) real meal entries match 1-to-1 on CGM timestamps (`0` EN-only or ZH-only real rows).
- **Placeholders (`Missing`):** `135` T1DM (`'data not available'` / `'未记录'`) and `745` T2DM English placeholders (`730` `'data not available'`, `15` `'Data not available'`) vs `742` Chinese `'未记录'` (`3` T2DM rows have `'data not available'` in EN with `NaN` in ZH).
- **Food weights vs. carbohydrates:** Entries contain free-text dish lists with **individual food-item weights** (e.g., `"Rice 100 g\nSpinach 150 g\nBeef 15 g"`; `395/407` T1DM and `3,042/3,063` T2DM entries include `g`/`ml` units), **not** carbohydrate grams. Numeric carbohydrate intake is **unavailable**.

### 5.2 Insulin Data Breakdown (Keeping Categories Strictly Separate)

| Insulin Column | Cohort | Positive Numeric | Confirmed Zero (`0`) | Valid Non-Numeric Event | Anomalous / Misplaced String | Missing (`NaN`) | Sessions w/ Valid Records |
|---|---|---:|---:|---:|---:|---:|---:|
| `Insulin dose - s.c.` | T1DM | — | `0` | `371` (free-text `IU`) | `0` | `15,324` | `13 / 16` |
| `Insulin dose - s.c.` | T2DM | — | `0` | `828` (free-text `IU`) | `0` | `111,647` | `54 / 109` |
| `CSII - bolus` | T1DM | `217` | `4` | `2` (`temporarily suspend...`) | `0` | `15,472` | `11 / 16` |
| `CSII - bolus` | T2DM | `535` | `19` | `0` | `1` (`acarbose 50 mg`) | `111,920` | `34 / 109` |
| `CSII - basal` | T1DM | `372` | `13` | `10` (`temporarily suspend...`) | `0` | `15,300` | `11 / 16` |
| `CSII - basal` | T2DM | `1,083` | `4` | `2` (`temporarily suspend...`) | `0` | `111,386` | `33 / 109` |
| `Insulin dose - i.v.` | T1DM | — | `0` | `19` (free-text `IU`) | `0` | `15,676` | `5 / 16` |
| `Insulin dose - i.v.` | T2DM | — | `0` | `9` (free-text `IU`) | `1` (stray header string) | `112,465` | `5 / 109` |

- **Any valid insulin (`s.c.`, numeric `CSII`, or valid `i.v.`):** `16/16` (`100%`) T1DM sessions and `64/109` (`58.7%`) T2DM sessions (`80/125` = `64.0%` total, all `80` also having real meal records).
- **Critical rule:** Never convert `Missing` (`NaN`) insulin cells into confirmed `Zero` doses, and never assume the `45` T2DM sessions lacking time-series insulin records received zero insulin (even though their summary `Hypoglycemic Agents` field lists oral agents or `"none"`).

### 5.3 Feature Classification

| Feature Category | Verified Dataset Fields |
|---|---|
| **Static features** | Demographics & baseline attributes (`Gender`, `Age`, `Height`, `Weight`, `BMI`, `Type of Diabetes`, `Duration of Diabetes`, `Smoking History`, `Alcohol Drinking History`, complications). |
| **Clinical visit features** | Single-point lab & clinical history (`HbA1c`, `Glycated Albumin`, `Fasting/2h-PP Plasma Glucose`, `C-peptide`, `Insulin`, lipids, renal panel, `Hypoglycemia`). Not continuous time series. |
| **Time-dependent features** | `CGM`, `CBG`, `Blood Ketone`, `Dietary intake` / `饮食`/`进食量`, `Insulin dose - s.c.`, `CSII - bolus`, `CSII - basal`, `Insulin dose - i.v.`, `Non-insulin hypoglycemic agents`. |
| **Future-known features** | Calendar/time features derived from `Date` (if justified and evaluated separately in Model A2 / Model B). |
| **Unavailable features** | Numeric carbohydrate grams, physical activity / exercise, sleep, heart rate, stress. |

![Patient Data Availability](visualizations/04_patient_data_availability.png)

---

## 6. Patient Leakage, Imbalance & Forecasting Design Implications

- **Patient-disjoint splitting:** Because `10` patients (`2` T1DM, `8` T2DM) contribute `23` of the `125` sessions, train/validation/test splits **must** group by `base_id` so sessions from the same patient never span multiple splits.
- **Cohort imbalance:** `T2DM` has `8.33×` as many unique patients (`100` vs `12`) and `7.17×` as many total rows (`112,475` vs `15,695`) as `T1DM`, requiring stratified evaluation.
- **15-minute nominal sampling implications:**
  - `30-minute` horizon = **`2` nominal steps**; `60-minute` horizon = **`4` nominal steps** (valid only on grid-aligned timestamps).
  - Final lookback length, input step count, output tensor shape, and gap-handling rules will be decided in Phase 3 (replacing earlier 5-min / 120-min / 24-step assumptions).

---

## 7. Corrected Model Definitions & Suitability Comparison

- **Model A — Strict glucose-only baseline:** Inputs = historical `CGM` readings **only**. Outputs = 30-min (`+2` nominal steps) and 60-min (`+4` nominal steps) glucose forecasts. No meal, insulin, activity, static clinical, or calendar features.
- **Optional Model A2 — CGM + known time features:** Inputs = historical `CGM` + explicitly documented calendar/time features; must be reported separately from strict Model A.
- **Model B — Multi-input forecasting:** Potential inputs = historical `CGM` + verified meal-event/food-weight features (where usable) + valid insulin/oral-agent features + justified static clinical features (no carbohydrate grams; no physical activity; `Missing` ≠ `Zero`). Candidate cohort policies to evaluate in Phase 3 (not yet selected):
  1. Full cohort (`125` sessions) with explicit missingness indicators.
  2. Insulin-observed subset (`80` sessions).
  3. Meal-and-insulin-observed subset (`80` sessions, identical to #2 since all `125` sessions have real meals).
  All comparisons between Model A, Model A2, and Model B must use comparable patient populations and leakage-safe evaluation.

| Criteria | Model A (Strict Glucose-Only) | Model A2 (CGM + Time, Optional) | Model B (Multi-Input) |
|---|---|---|---|
| **CGM availability** | `128,157` readings across `125` sessions (`112` patients) | Same as Model A | Same CGM base (`125` sessions) |
| **Additional inputs** | None | Calendar/time features from `Date` | Parsed meal events/food weights, valid insulin, oral meds, justified static baseline (no carbs/exercise) |
| **Usable population** | `112` patients / `125` sessions | `112` patients / `125` sessions | `125` sessions w/ missingness masks, or `80` sessions (`16` T1DM + `64` T2DM) w/ valid insulin |
| **Main limitations** | Cannot anticipate unannounced meals or boluses | Still blind to meals/insulin | Free-text parsing required; no carbs/activity; 45 T2DM sessions lack insulin logs |
| **Feasibility** | **High** | **High** | **Moderate / Conditional** |
