# Datasets Documentation — GlucoPredict AI

> [!IMPORTANT]
> Raw patient records under `data/raw/` are excluded from Git via `.gitignore` and must never be committed, uploaded to external services, or redistributed without verifying upstream usage and license rights. All patient/session examples in this document are structural or pseudonymous.

---

## Terminology Conventions

- **Patient:** A unique base patient identifier (`base_id`).
- **Session:** An individual recording workbook (`<base_id>_<visit_index>_<YYYYMMDD>.xls[x]`).
- **CGM reading:** A timestamped continuous interstitial sensor glucose measurement (`CGM`).
- **Clinical measurement:** A single-point laboratory or capillary spot-check measurement (`CBG`, summary FPG/2h-PPG, HbA1c, etc.).
- **Missing:** No usable value recorded (`NaN`, `"/"`, `"data not available"`, `"未记录"`).
- **Zero:** An explicitly recorded numerical `0` / `0.0` value (distinct from missing).

---

## 1. Dataset Sources & Provenance

- **Primary Cohorts:** Official **ShanghaiT1DM** (Type 1 Diabetes Mellitus) and **ShanghaiT2DM** (Type 2 Diabetes Mellitus) datasets, copied from local archive `D:\diabetes_datasets` into `data/raw/`.
- **Local Release Note (`D:\diabetes_datasets\note.txt`, dated `2023/10/26`):** Documents an addition of 188 CGM rows across two ShanghaiT2DM sessions, including 13 missing CGM readings caused by a CGM device replacement mid-session.
- **Source & License Status:** `SOURCE / LICENSE NOT VERIFIED` — no `LICENSE` file, citation manifest, or upstream URL was bundled in `D:\diabetes_datasets` or verified in existing project docs. Dataset usage and redistribution rights must be verified before public redistribution or publication.

---

## 2. Folder Structure & File Breakdown

```text
data/
├── raw/                          # Git-ignored raw records & summary workbooks (128 files, 12,931,167 bytes)
│   ├── Shanghai_T1DM/            # 16 raw session files (3,386,744 bytes) + 1 OS metadata .DS_Store (6,148 bytes)
│   ├── Shanghai_T2DM/            # 109 raw session files (9,483,176 bytes)
│   ├── Shanghai_T1DM_Summary.xlsx  # 16 rows × 33 columns (16,411 bytes; sheet: T1DM)
│   └── Shanghai_T2DM_Summary.xlsx  # 109 rows × 33 columns (38,688 bytes; sheet: T2DM)
├── interim/                      # Empty (reserved for Phase 3+)
└── processed/                    # Empty (reserved for Phase 3+)
```

- **Raw patient session files:** `125` Excel files (`12,869,920` bytes total).
- **Summary clinical workbooks:** `2` Excel files (`55,099` bytes total), copied and verified via SHA-256 (`BB77B56B762397EEB32DD892D35E0A6C28939BA3AA4B11FCAA5607E26EA62D00` for T1DM Summary; `5D2C8CC9AB5477910D69BF1ADA30DB12EFFB542D536706345FE3A74468A2FA16` for T2DM Summary).
- **Operating-system metadata:** `1` `.DS_Store` file (`6,148` bytes) in `Shanghai_T1DM/` (not counted as a dataset file). `126` macOS AppleDouble (`._*`) resource-fork files in `D:\diabetes_datasets\__MACOSX\` were excluded during acquisition.

---

## 3. Patient & Session Counts

| Cohort | Summary Workbook | Raw Session Files | Unique Base Patients | Multi-Session Patients | Total Rows | Valid CGM Readings | Session Duration (Hours) |
|---|---|---:|---:|---:|---:|---:|---:|
| **ShanghaiT1DM** | `Shanghai_T1DM_Summary.xlsx` (16 × 33) | 16 (12 `.xls`, 4 `.xlsx`) | 12 | 2 (6 sessions) | 15,695 | 15,695 | 89.0 – 334.5 (med 235.0) |
| **ShanghaiT2DM** | `Shanghai_T2DM_Summary.xlsx` (109 × 33) | 109 (89 `.xls`, 20 `.xlsx`) | 100 | 8 (17 sessions) | 112,475 | 112,462 | 61.5 – 334.5 (med 304.25) |
| **Combined** | 2 workbooks (125 rows) | **125** sessions | **112** | **10** (23 sessions) | **128,170** | **128,157** | **61.5 – 334.5** |

---

## 4. Data Types & Schema Overview

### 4.1 Raw Session Files (`<base_id>_<visit_index>_<YYYYMMDD>.xls[x]`)

Each session workbook contains 11 columns in consistent positional order, with 5 distinct header-spelling/language variants in `Shanghai_T2DM` (1 uniform schema in `Shanghai_T1DM`).

| Canonical Proposal | Observed Raw Headers (All 125 Files) | Data Type / Format | Unit |
|---|---|---|---|
| `timestamp` | `Date` (125) | Datetime (`YYYY-MM-DD HH:MM:SS`); **15-min** nominal interval | timestamp |
| `cgm` | `CGM (mg / dl)` (123), `CGM ` (2) | Float (`39.6`–`475.2`); `39.6` is sensor floor | `mg/dL` |
| `cbg` | `CBG (mg / dl)` (123), `CBG ` (2) | Float (sparse fingerstick clinical measurements) | `mg/dL` |
| `blood_ketone` | `Blood Ketone (mmol / L)` (123), `Blood Ketone ` (2) | Float (sparse clinical measurements) | `mmol/L` |
| `dietary_intake` | `Dietary intake` (125) | Free-text dish names + individual food weights, or `"data not available"` / `"Data not available"` | text / `g`, `ml` |
| `dietary_intake_zh` | `饮食` (123; "diet"), `进食量` (2; "food intake amount") | Chinese free-text dish names + food weights, or `"未记录"` ("not recorded") | text / `g`, `ml` |
| `insulin_sc` | `Insulin dose - s.c.` (125) | Free-text regimen + dose (e.g., `"Novolin R, 4 IU"`) | text / `IU` |
| `non_insulin_agents` | `Non-insulin hypoglycemic agents` (125) | Free-text oral medication + dose | text / `mg`, `g` |
| `csii_bolus` | `CSII - bolus insulin (Novolin R, IU)` (122), `... (Novolin R  IU)` (1), `CSII - bolus insulin ` (2) | Float (`>=0`, includes explicit `0`s) + 3 non-numeric cells | `IU` |
| `csii_basal` | `CSII - basal insulin (Novolin R, IU / H)` (121), `... (Novolin R  IU / H)` (1), `CSII - basal insulin ` (2), `胰岛素泵基础量 (Novolin R, IU / H)` (1) | Float (`>=0`, includes explicit `0`s) + 12 `"temporarily suspend insulin delivery"` cells | `IU/h` |
| `insulin_iv` | `Insulin dose - i.v.` (125) | Free-text infusion string (1 stray header cell in T2DM) | text / `IU`, `ml` |

### 4.2 Summary Workbooks (`Shanghai_T1DM_Summary.xlsx`, `Shanghai_T2DM_Summary.xlsx`)

Each workbook has 33 columns containing visit-level demographics, diabetes history, complications, medications, and single-point clinical measurements. Missing values are encoded as `"/"` (`0` native `NaN`s). Two columns differ slightly in capitalization/spacing between T1DM and T2DM (`Duration of Diabetes  (years)` vs `Duration of diabetes (years)`; `2-hour Postprandial Insulin (pmol/L)` vs `2-hour Postprandial insulin (pmol/L)`). Every `Patient Number` matches a raw session filename stem 1-to-1 (`16/16` T1DM, `109/109` T2DM).

---

## 5. Known Limitations

1. **Nominal 15-minute CGM sampling (not 5-minute):** `128,020` intervals are exact `900.000s` (`15.0` min), `13` are sub-second jitter intervals (`899.985s`–`899.995s`) on the `13` missing-CGM rows in `T2_P030_V0`, and `12` are longer gaps (`17.001`–`60.0` min across `7` sessions). At the nominal 15-min grid, 30 min = `2` steps and 60 min = `4` steps; final lookback length and gap-handling policies will be determined in Phase 3.
2. **Sensor floor observations:** `485` CGM readings (`156` T1DM, `329` T2DM) sit at `39.6 mg/dL` (`2.2 mmol/L × 18`), representing valid sensor-floor observations rather than missing values.
3. **No carbohydrate grams:** `Dietary intake` provides unstructured meal descriptions and individual food-item weights (`g`), with ~20–25% missing placeholders (`"data not available"` / `"未记录"`), **not** carbohydrate quantities.
4. **Incomplete & heterogeneous insulin records:** `Insulin dose - s.c.` and `i.v.` are free text; CSII columns mix numeric doses (including explicit `0`s) with text events; `45/109` T2DM sessions have no recorded insulin events (`Missing` ≠ `Zero` confirmed dose).
5. **Unavailable variables:** Physical activity / exercise, sleep, heart rate, and stress are completely absent.
6. **Multi-session patient leakage & cohort imbalance:** `10` patients (`2` T1DM, `8` T2DM) contribute `23` sessions; Phase 3 splits must group by `base_id`. T2DM outnumbers T1DM by `8.33×` in patients (`100` vs `12`) and `7.17×` in total rows (`112,475` vs `15,695`).
7. **Legacy `.xls` & workbook quirks:** `101` files are legacy `.xls` (`xlrd>=2.0.1`), `5` T2DM header variants exist, and `1` T2DM `.xlsx` workbook has a mismatched sheet tab name.
