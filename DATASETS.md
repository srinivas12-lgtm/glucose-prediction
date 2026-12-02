# Datasets Documentation — GlucoPredict AI

> [!IMPORTANT]
> Raw patient datasets under `data/raw/` are excluded from Git via `.gitignore` and must never be committed or redistributed without verifying the upstream license terms. All examples and identifiers in this document are structural or pseudonymous.

---

## 1. Dataset Sources & Provenance

- **Primary Cohorts:** Official **ShanghaiT1DM** (Type 1 Diabetes Mellitus) and **ShanghaiT2DM** (Type 2 Diabetes Mellitus) datasets, copied from local archive `D:\diabetes_datasets` into `data/raw/`.
- **Local Release Note (`D:\diabetes_datasets\note.txt`, dated `2023/10/26`):** Documents an update adding 188 CGM rows across two ShanghaiT2DM sessions, including a 13-row missing CGM window caused by a CGM device replacement mid-session.
- **External URL & License Status:** `SOURCE NOT VERIFIED` — no `LICENSE` file or upstream URL metadata was bundled in the local dataset directory. Verify official Figshare / publication licensing terms before external sharing or clinical/commercial reuse.

---

## 2. Folder Structure

```text
data/
├── raw/                          # Git-ignored raw patient records & summary workbooks
│   ├── Shanghai_T1DM/            # 16 Excel (.xls/.xlsx) CGM sessions + 1 macOS .DS_Store
│   ├── Shanghai_T2DM/            # 109 Excel (.xls/.xlsx) CGM sessions
│   ├── Shanghai_T1DM_Summary.xlsx  # 16 rows × 33 columns (sheet: T1DM)
│   └── Shanghai_T2DM_Summary.xlsx  # 109 rows × 33 columns (sheet: T2DM)
├── interim/                      # Empty (reserved for Phase 3+)
└── processed/                    # Empty (reserved for Phase 3+)
```

macOS AppleDouble metadata (`D:\diabetes_datasets\__MACOSX\`) was excluded from copying. Both summary workbooks were copied and verified via identical SHA-256 checksums (`BB77B56B762397EEB32DD892D35E0A6C28939BA3AA4B11FCAA5607E26EA62D00` for T1DM Summary; `5D2C8CC9AB5477910D69BF1ADA30DB12EFFB542D536706345FE3A74468A2FA16` for T2DM Summary).

---

## 3. Dataset Descriptions & Counts

| Cohort | Summary Workbook | Raw Time-Series Files | Unique Base Patients | Multi-Visit Patients | Total Rows | Recording Duration (Hours) |
|---|---|---:|---:|---:|---:|---:|
| **ShanghaiT1DM** | `Shanghai_T1DM_Summary.xlsx` (16 × 33) | 16 (12 `.xls`, 4 `.xlsx`) | 12 | 2 (3 visits each) | 15,695 | 89.0 – 334.5 (median 235.0) |
| **ShanghaiT2DM** | `Shanghai_T2DM_Summary.xlsx` (109 × 33) | 109 (89 `.xls`, 20 `.xlsx`) | 100 | 8 (17 visits total) | 112,475 | 61.5 – 334.5 (median 304.25) |
| **Combined** | 2 workbooks (125 rows) | **125** Excel files | **112** | **10** | **128,170** | **61.5 – 334.5** |

---

## 4. Data Types & Schema Overview

### 4.1 Time-Series Files (`<base_id>_<visit_index>_<YYYYMMDD>.xls[x]`)

Each session workbook contains 11 columns across 5 observed header-spelling/language variants (1 in T1DM, 5 in T2DM):

| Canonical Field | Raw Header Variants Observed | Format / Unit | Category |
|---|---|---|---|
| Timestamp | `Date` | Datetime (`YYYY-MM-DD HH:MM:SS`), **15-minute** nominal interval | Timestamp |
| CGM Glucose | `CGM (mg / dl)`, `CGM ` | Numeric (`mg/dL`), range `39.6`–`475.2` | Time-dependent target |
| Capillary Blood Glucose | `CBG (mg / dl)`, `CBG ` | Numeric (`mg/dL`), sparse spot checks | Time-dependent observed |
| Blood Ketone | `Blood Ketone (mmol / L)`, `Blood Ketone ` | Numeric (`mmol/L`), sparse spot checks | Time-dependent observed |
| Dietary Intake (EN) | `Dietary intake` | Free-text meal items & food weights (g), or `"data not available"` | Time-dependent event |
| Dietary Intake (ZH) | `饮食`, `进食量` | Chinese meal items & food weights (g), or `"未记录"` | Time-dependent event |
| Subcutaneous Insulin | `Insulin dose - s.c.` | Free-text regimen + dose (e.g., `"Novolin R, 4 IU"`) | Time-dependent event |
| Oral / Non-Insulin Meds | `Non-insulin hypoglycemic agents` | Free-text medication + dose (e.g., `"metformin 0.5 g"`) | Time-dependent event |
| CSII Bolus Insulin | `CSII - bolus insulin (Novolin R, IU)`, `... (Novolin R  IU)`, `CSII - bolus insulin ` | Mostly numeric (`IU`); rare text notes | Time-dependent event |
| CSII Basal Insulin | `CSII - basal insulin (Novolin R, IU / H)`, `... (Novolin R  IU / H)`, `CSII - basal insulin `, `胰岛素泵基础量 (Novolin R, IU / H)` | Mostly numeric (`IU/h`); rare `"temporarily suspend insulin delivery"` | Time-dependent event |
| Intravenous Insulin | `Insulin dose - i.v.` | Free-text infusion string (1 anomalous header-string cell in T2DM) | Time-dependent event |

### 4.2 Summary Workbooks (`Shanghai_T1DM_Summary.xlsx`, `Shanghai_T2DM_Summary.xlsx`)

Each workbook has 33 columns containing visit-level demographics, diabetes history, complications, medications, and laboratory measurements (FPG, 2h-PPG, C-peptide, insulin, HbA1c, glycated albumin, lipids, renal panel, hypoglycemia flag). Missing values are encoded as `"/"` rather than `NaN`. Every `Patient Number` matches a raw time-series filename stem 1-to-1 (`16/16` in T1DM, `109/109` in T2DM).

---

## 5. Known Limitations

1. **15-minute CGM sampling (not 5-minute):** Every session has a 15-minute mode interval. A 30-minute horizon is 2 steps ahead and a 60-minute horizon is 4 steps ahead.
2. **No direct carbohydrate grams:** `Dietary intake` contains unstructured text descriptions and food weights in grams, with ~20–25% `"data not available"` placeholders, and no direct carb-gram column.
3. **Heterogeneous free-text insulin & medication fields:** `Insulin dose - s.c.`, `Insulin dose - i.v.`, and `Non-insulin hypoglycemic agents` require text parsing; T2DM insulin is only present in `64/109` sessions (`58.7%`).
4. **No physical activity, sleep, heart rate, or stress data:** Completely absent from all raw and summary files.
5. **Sensor floor clipping & isolated gaps:** CGM readings floor at `39.6 mg/dL` (`485` rows total), and 1 T2DM session has `13` missing CGM rows (`0.01%` overall) due to a sensor swap.
6. **Multi-visit patient leakage risk:** 10 patients (2 T1DM, 8 T2DM) appear multiple times across separate sessions (`base_id` shared); train/val/test splits must group by `base_id`.
7. **Legacy `.xls` & schema drift:** 101 files use legacy `.xls` format (requiring `xlrd>=2.0.1`), 5 T2DM header variants exist, and 1 T2DM `.xlsx` file has a mismatched internal sheet tab name.
