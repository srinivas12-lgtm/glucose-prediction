# Phase 2 — Detailed Dataset Inspection & Feasibility Report

**Inspection Script:** [inspect_datasets.py](file:///d:/OneDrive/Desktop/glucose%20prediction/scripts/inspect_datasets.py)  
**Supporting Artifacts:** [FILE_INVENTORY.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/FILE_INVENTORY.csv) · [PATIENT_MAPPING.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/PATIENT_MAPPING.csv) · [DATA_QUALITY_REPORT.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/DATA_QUALITY_REPORT.csv)  
**Privacy Policy:** All patient/session references in this report use pseudonymous IDs (`T1_P01_V0`, `T2_P001_V0`, etc.).

---

## 1. Summary Excel Workbook Verification

Independent inspection of `data/raw/Shanghai_T1DM_Summary.xlsx` and `data/raw/Shanghai_T2DM_Summary.xlsx` confirms:

| Property | `Shanghai_T1DM_Summary.xlsx` | `Shanghai_T2DM_Summary.xlsx` |
|---|---|---|
| Sheet Name | `T1DM` | `T2DM` |
| Dimensions | `16` rows × `33` columns | `109` rows × `33` columns |
| Distinct `Patient Number` | `16` | `109` |
| Distinct Base Patient IDs | `12` (`2` patients have `3` visits each) | `100` (`8` patients have multiple visits: `9` extra rows) |
| Exact Duplicate Rows | `0` | `0` |
| Native `NaN` Cells | `0` | `0` |
| Missing Marker (`"/"`) | Present in `11` lab columns (up to `6/16` = `37.5%` in 2h Postprandial Insulin) | Present in `16` lab columns (up to `55/109` = `50.5%` in 2h Postprandial insulin) |
| Exact Match to Raw Stems | `16 / 16` (`100%`) | `109 / 109` (`100%`) |

### Verified Structural Observations
- **Header differences between T1DM and T2DM:**
  - `Duration of Diabetes  (years)` (T1DM, capitalized + double space) vs. `Duration of diabetes (years)` (T2DM).
  - `2-hour Postprandial Insulin (pmol/L)` (T1DM) vs. `2-hour Postprandial insulin (pmol/L)` (T2DM).
- **Repeated base IDs represent distinct clinical visits/sessions:** Inspection of repeated base IDs confirms distinct visit indices (`_0_`, `_1_`, `_2_`), distinct date suffixes (`YYYYMMDD`), and updated clinical measurements (e.g., changing HbA1c values across visits).
- **Safe joinability:** Every `Patient Number` (`<base_id>_<visit_index>_<YYYYMMDD>`) matches a raw Excel filename stem 1-to-1 with zero unmatched records in either cohort (`125 / 125`). Joining summary covariates to sessions via exact `Patient Number` == filename stem is deterministic and safe, **provided** summary fields are treated strictly as static session/visit baselines (never as time-varying measurements).

![Summary Workbook Missingness](visualizations/06_summary_workbook_missingness.png)

---

## 2. Raw File Inventory Overview

Total files inventoried under `data/raw/`: **128 files** (`12,931,167` bytes / ~`12.33 MiB`), detailed in [FILE_INVENTORY.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/FILE_INVENTORY.csv).

| Category | Extension | Classification | File Count | Total Size (Bytes) |
|---|---|---|---:|---:|
| `T1DM` | `.xls` | `patient_timeseries` | 12 | 3,252,736 |
| `T1DM` | `.xlsx` | `patient_timeseries` | 4 | 134,008 |
| `T1DM` | `.xlsx` | `summary_clinical` | 1 | 16,411 |
| `T1DM` | `(none)` | `metadata` (`.DS_Store`) | 1 | 6,148 |
| `T2DM` | `.xls` | `patient_timeseries` | 89 | 8,894,464 |
| `T2DM` | `.xlsx` | `patient_timeseries` | 20 | 588,712 |
| `T2DM` | `.xlsx` | `summary_clinical` | 1 | 38,688 |
| **Total** | | | **128** | **12,931,167** |

- **Unreadable files:** `0` (all `127` Excel files parsed cleanly with `openpyxl` / `xlrd`).
- **Notable file anomalies:**
  - `T1DM` contains 1 macOS `.DS_Store` metadata file (`6,148` bytes) that must be ignored by loaders.
  - One T1DM `.xls` file is `2,187,776` bytes despite having only `536` rows (workbook formatting/binary bloat).
  - One T2DM `.xlsx` file has an internal sheet tab name matching a different visit stem (`sheet_matches_filename = False`), so loaders must read sheet index `0` rather than assuming the sheet name equals the filename.
  - **5 distinct column header variants** exist across `Shanghai_T2DM` (whitespace/missing unit suffixes in 2 files, missing commas in 1 file, `进食量` vs `饮食` in 2 files, Chinese `胰岛素泵基础量 (Novolin R, IU / H)` in 1 file).

---

## 3. Raw CGM Time-Series Analysis

| Metric | ShanghaiT1DM (16 sessions / 12 patients) | ShanghaiT2DM (109 sessions / 100 patients) |
|---|---:|---:|
| Total Observations (Rows) | `15,695` | `112,475` |
| Observations per Session (Min / Med / Max) | `357` / `940` / `1,339` | `247` / `1,218` / `1,339` |
| Recording Duration (Hours: Min / Med / Mean / Max) | `89.0` / `235.0` / `245.0` / `334.5` | `61.5` / `304.25` / `257.75` / `334.5` |
| Glucose Unit | `mg/dL` | `mg/dL` |
| CGM Missing Rows | `0` (`0.00%`) | `13` (`0.01%`, all in `T2_P030_V0`) |
| Non-Numeric / `<= 0` CGM Values | `0` / `0` | `0` / `0` |
| Invalid / Duplicate Timestamps | `0` / `0` | `0` / `0` |
| Sampling Interval Mode / Median / Min | `15.0` / `15.0` / `15.0` min | `15.0` / `15.0` / `15.0` min |
| Sampling Interval Mean / Max | `15.00` / `30.0` min | `15.00` / `60.0` min |
| Consecutive Intervals `== 15 min` | `15,678 / 15,679` (`99.994%`) | `112,355 / 112,366` (`99.990%`, incl. 13 sub-second jitter diffs `~899.99s`) |
| Timestamp Gaps (`> 15 min`) | `1` gap (`30.0` min in 1 session) | `11` gaps across 6 sessions (`17.0`–`60.0` min) |
| CGM Min / P1 / Median / Mean / P99 / Max | `39.6` / `41.4` / `156.6` / `164.75` / `349.2` / `475.2` | `39.6` / `57.6` / `129.6` / `140.16` / `298.8` / `468.0` |
| CGM at Sensor Floor (`39.6 mg/dL`) | `156` rows (`0.99%`) | `329` rows (`0.29%`) |
| CGM `< 54` / `< 70` / `> 250` / `> 400` mg/dL | `443` / `1,200` / `2,116` / `42` | `865` / `2,635` / `4,320` / `30` |

### Distinction of Glucose Measurement Types
- **`CGM` (`mg/dL`):** Continuous 15-minute interstitial glucose series (`128,157` valid observations across all `125` sessions).
- **`CBG` (`mg/dL`):** Intermittent capillary fingerstick blood glucose spot checks (`750` rows in `14/16` T1DM sessions; `3,269` rows in `94/109` T2DM sessions). Not equivalent to CGM and must not be merged into the CGM target stream.
- **Summary Fasting / 2-hr Postprandial Plasma Glucose (`mg/dL`):** Single-point clinical lab measurements in the summary workbooks; not time-stamped to the CGM stream.

![Sampling Interval Distribution](visualizations/01_sampling_interval_distribution.png)
![Recording Duration Distribution](visualizations/02_recording_duration_distribution.png)
![CGM Distribution](visualizations/03_cgm_distribution_t1dm_vs_t2dm.png)
![Sample Patient Traces](visualizations/05_sample_patient_traces.png)

---

## 4. Additional Input Variables & Feature Classification

| Variable | Exists? | Files Containing It | Format & Timestamps | Alignable w/ CGM? | Missing / Placeholder Rate | Usable Sessions |
|---|---|---|---|---|---|---|
| **Meal descriptions (`Dietary intake`, `饮食`/`进食量`)** | **Yes** | `16/16` T1DM, `109/109` T2DM | Free-text meal items + food weights (g) on CGM rows | Yes (already on 15-min `Date` rows) | Sparse events (~3.4% of rows); **24.9%** (T1DM) & **19.6%** (T2DM) of non-null cells are `"data not available"` / `"未记录"` | `16/16` T1DM (`407` real events), `109/109` T2DM (`3,063` real events) |
| **Carbohydrate intake (grams)** | **No** | — | Not recorded directly; would require external nutrition lookup on free-text food items | N/A | 100% unavailable | `0` |
| **Subcutaneous insulin (`Insulin dose - s.c.`)** | **Yes** | `13/16` T1DM, `54/109` T2DM | Free-text drug + dose (IU) on CGM rows | Yes | Event-sparse (`2.36%` T1DM, `0.74%` T2DM rows) | `13/16` T1DM, `54/109` T2DM |
| **CSII bolus (`Novolin R, IU`)** | **Yes** | `11/16` T1DM, `35/109` T2DM (`34` numeric) | Numeric IU (3 non-numeric strings total: `"temporarily suspend..."`, `"acarbose 50 mg"`) | Yes | Event-sparse (`1.42%` T1DM, `0.49%` T2DM rows) | `11/16` T1DM, `34/109` T2DM |
| **CSII basal (`Novolin R, IU/H`)** | **Yes** | `11/16` T1DM, `34/109` T2DM (`33` numeric) | Numeric IU/h (`12` non-numeric `"temporarily suspend..."` rows) | Yes | Event-sparse (`2.52%` T1DM, `0.97%` T2DM rows) | `11/16` T1DM, `33/109` T2DM |
| **Intravenous insulin (`Insulin dose - i.v.`)** | **Yes** | `5/16` T1DM, `6/109` T2DM (`5` real) | Free-text infusion string (`1` stray header cell in T2DM) | Yes | Very rare (`0.12%` T1DM, `0.01%` T2DM rows) | `5/16` T1DM, `5/109` T2DM |
| **Non-insulin agents** | **Yes** | `8/16` T1DM, `92/109` T2DM | Free-text oral med + dose on CGM rows | Yes | Event-sparse (`0.92%` T1DM, `1.93%` T2DM rows) | `8/16` T1DM, `92/109` T2DM |
| **CBG & Blood Ketone** | **Yes** | CBG: `14/16` T1, `94/109` T2; Ketone: `5/16` T1, `8/109` T2 | Numeric spot checks on CGM rows | Yes | Very sparse (CBG ~3–4.8%, Ketone <0.3%) | CBG `108/125`, Ketone `13/125` |
| **Physical activity / exercise** | **No** | — | Absent | N/A | 100% unavailable | `0` |
| **Sleep / Heart rate / Stress** | **No** | — | Absent | N/A | 100% unavailable | `0` |

### Feature Classification Table

| Feature Category | Variables Confirmed in Dataset |
|---|---|
| **Static features** | Summary workbook demographics & baseline attributes: `Gender`, `Age`, `Height`, `Weight`, `BMI`, `Type of Diabetes`, `Duration of Diabetes`, `Smoking History`, `Alcohol Drinking History`, complications/comorbidities (constant per visit/session). |
| **Clinical visit features** | Summary workbook lab & history fields (`HbA1c`, `Glycated Albumin`, `Fasting/2h-PP Plasma Glucose`, `C-peptide`, `Insulin`, lipids, renal markers, `Hypoglycemia (yes/no)`). Single point-in-time records; **must not** be treated as continuous measurements. |
| **Time-dependent features** | `CGM (mg/dL)` (continuous 15-min), `CBG (mg/dL)`, `Blood Ketone`, `Dietary intake` (free text + placeholders), `Insulin dose - s.c.`, `CSII - bolus`, `CSII - basal`, `Insulin dose - i.v.`, `Non-insulin hypoglycemic agents`. |
| **Future-known features** | Calendar/cyclical time features derived from `Date` (e.g., hour of day, day of week, elapsed time). Future meal/insulin entries must **not** be leaked into Model B inputs unless explicitly treated as known scheduled regimens. |
| **Unavailable features** | Carbohydrate grams (`carbs_g`), physical activity / exercise, step count, heart rate, sleep, stress. |

![Patient Data Availability](visualizations/04_patient_data_availability.png)

---

## 5. Patient-Level Consistency & Privacy Mapping

- **T1DM:** `12` unique base patients across `16` sessions (`10` with 1 session; `2` with 3 sessions).
- **T2DM:** `100` unique base patients across `109` sessions (`92` with 1 session; `7` with 2 sessions; `1` with 3 sessions).
- **Total:** `112` unique patients, `125` CGM sessions, `100%` (`125/125`) deterministic summary-to-CGM linkage via `Patient Number` == filename stem.
- Full pseudonymous mapping is stored in [PATIENT_MAPPING.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/PATIENT_MAPPING.csv) using SHA-256 ID prefixes without exposing raw IDs.

---

## 6. Data Quality Summary

Detailed per-session metrics are recorded in [DATA_QUALITY_REPORT.csv](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_2/DATA_QUALITY_REPORT.csv). Key quality findings:

1. **High CGM completeness:** `99.99%` complete overall (`0` missing in T1DM; `13` missing in `T2_P030_V0`).
2. **Timestamp integrity:** `0` invalid timestamps and `0` duplicate timestamps across all `128,170` rows; `12` gaps `> 15 min` total across `7` sessions (max gap `60 min`), plus `13` rows with sub-second jitter (`~899.99s`) following a sensor swap.
3. **Sensor floor clipping:** `485` readings (`156` T1DM, `329` T2DM) sit exactly at `39.6 mg/dL` (`2.2 mmol/L` sensor floor). No negative or zero values exist.
4. **Cohort imbalance:** `T2DM` has `7.2×` as many rows (`112,475` vs `15,695`) and `8.3×` as many patients (`100` vs `12`) as `T1DM`, plus noticeably lower glucose variance (median `129.6` vs `156.6 mg/dL`).
5. **Dirty covariate cells:** `"data not available"` / `"未记录"` meal placeholders (~20–25% of non-null meal rows), `"temporarily suspend insulin delivery"` in numeric CSII columns, `"acarbose 50 mg"` inside `CSII - bolus`, and a stray header string inside `Insulin dose - i.v.`.

---

## 7. Suitability Analysis: Model A (Glucose-Only) vs. Model B (Multi-Input)

| Criteria | Model A — Glucose-Only | Model B — Multi-Input |
|---|---|---|
| **CGM availability** | Excellent: `128,157` valid 15-min readings across all `125` sessions (`112` patients). | Same CGM base (`125` sessions), but covariate coverage varies widely. |
| **Additional inputs** | Not required (only CGM + derived past/known calendar time features). | Meals (free-text food + g, no carbs), `s.c.`/`i.v.`/`CSII` insulin, oral agents, sparse CBG/ketone. **No** exercise/HR/sleep/carbs. |
| **Usable patients / sessions** | **All 112 patients / 125 sessions** (`61.5`–`334.5` hours each). | Meals: `125/125` sessions (after filtering ~20–25% placeholders); Any valid insulin: **`16/16` T1DM (`100%`)**, **`64/109` T2DM (`58.7%`)** -> **`80/125` sessions (`64%`)** with both meal + insulin. |
| **Data completeness** | `100%` T1DM, `99.99%` T2DM CGM completeness; `0` duplicate/invalid timestamps. | Event-sparse (~0.5–3.4% rows); free-text drug/food strings require structured NLP/regex extraction; 45 T2DM sessions lack insulin records (managed on oral meds/diet). |
| **Timestamp alignment** | Native 15-min grid. | Covariates are already recorded on the exact 15-min CGM `Date` rows (no cross-file timestamp join error). |
| **Main limitations** | Cannot anticipate unannounced future meals or insulin boluses before glucose responds. | Requires deterministic text-to-numeric parsing of meal/insulin/oral-agent strings; lacks carbohydrate grams & exercise; insulin missing in 41.3% of T2DM sessions; risk of future-leakage if post-`t` events are exposed. |
| **Feasibility** | **High (Ready for Phase 3).** Clean, uniform 15-min CGM histories support both 30-min (2-step) and 60-min (4-step) forecasting across all 112 patients. | **Conditional / Moderate.** Feasible as a binary/parsed-dose event model (meal-event indicator + parsed total insulin IU + oral-agent flag + static/time features) on T1DM + insulin-treated subset, or full cohort with zero-filled/masked insulin modalities — **cannot** include carb grams or exercise. |

---

## 8. Forecasting Design Implications (15-Minute Sampling)

- **Horizon step mapping:** With a confirmed **15-minute** sampling interval:
  - `30-minute` forecast = **`+2` timesteps**
  - `60-minute` forecast = **`+4` timesteps**
- **Impact on prior documentation assumptions:** Earlier drafts in `PRD.md`, `DESIGN.md`, and `api/routes/prediction.py` assumed 5-minute sampling (e.g., `120 min / 5 min = 24 steps`, or `12 steps = 60 min`). At 15-minute sampling, `120 minutes = 8 steps`, while `24 steps = 6 hours` of history. Lookback length (`6h`, `12h`, or `24h` = `24`, `48`, or `96` steps) must be parameterized from `sampling_interval_minutes = 15` in Phase 3 configs rather than hardcoded.
- **Session sufficiency:** Even the shortest session (`247` rows = `61.5` hours) easily supports lookback windows of 2–24 hours plus 60-minute (`4`-step) targets.
- **Split strategy:** Because `10` patients have multiple visits, Phase 3 must split by **base patient ID** (`GroupKFold` / patient-disjoint split) to prevent data leakage across sessions of the same patient.
- **Scientific boundary:** Under Model A (glucose-only), postprandial spikes caused by unannounced meals occurring between `t` and `t + 60 min` are fundamentally unpredictable from CGM history alone; under Model B, only events recorded at or before `t` may enter encoder inputs (never future meal/bolus rows in `t+1..t+4`).
