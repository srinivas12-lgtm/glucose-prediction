# Phase 2 Summary — Dataset Acquisition, Inspection & Feasibility Analysis

## 1. What Was Inspected
- Existing project docs and code ([PRD.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PRD.md), [ARCHITECTURE.md](file:///d:/OneDrive/Desktop/glucose%20prediction/ARCHITECTURE.md), [DESIGN.md](file:///d:/OneDrive/Desktop/glucose%20prediction/DESIGN.md), [PHASE_1_AUDIT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/PHASE_1_AUDIT.md), [requirements.txt](file:///d:/OneDrive/Desktop/glucose%20prediction/requirements.txt), [.gitignore](file:///d:/OneDrive/Desktop/glucose%20prediction/.gitignore), [notebooks/inspect_dataset.py](file:///d:/OneDrive/Desktop/glucose%20prediction/notebooks/inspect_dataset.py), [src/data/adapters/shanghai_t2dm.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/adapters/shanghai_t2dm.py)).
- Source directory `D:\diabetes_datasets` (including `__MACOSX`, `note.txt`, and both summary workbooks).
- All `128` files inside `data/raw/` (`16` T1DM sessions, `1` `.DS_Store`, `109` T2DM sessions, `2` summary workbooks).

## 2. What Was Discovered
- `D:\diabetes_datasets\__MACOSX\Shanghai_T1DM` and `Shanghai_T2DM` contain **only** 210–344 byte macOS AppleDouble (`._*`) metadata files; the actual full-size `.xls`/`.xlsx` session files were already present in `data/raw/Shanghai_T1DM/` (`16` Excel + `.DS_Store`) and `data/raw/Shanghai_T2DM/` (`109` Excel).
- `D:\diabetes_datasets\Shanghai_T1DM_Summary.xlsx` and `Shanghai_T2DM_Summary.xlsx` were missing from `data/raw/` and have been copied and SHA-256 verified.
- CGM data across **all 125 sessions** is recorded at a **15-minute** interval (not 5-minute).

## 3. What Was Copied
- Copied `D:\diabetes_datasets\Shanghai_T1DM_Summary.xlsx` (`16,411` bytes, SHA-256 `BB77B56B762397EEB32DD892D35E0A6C28939BA3AA4B11FCAA5607E26EA62D00`) to `data/raw/Shanghai_T1DM_Summary.xlsx`.
- Copied `D:\diabetes_datasets\Shanghai_T2DM_Summary.xlsx` (`38,688` bytes, SHA-256 `5D2C8CC9AB5477910D69BF1ADA30DB12EFFB542D536706345FE3A74468A2FA16`) to `data/raw/Shanghai_T2DM_Summary.xlsx`.
- Verified both are ignored by `.gitignore` and excluded `data_analysis.ipynb`, `note.txt`, and `__MACOSX` resource forks.

## 4. File Counts
- **Total files in `data/raw/`:** `128` (`12,931,167` bytes).
  - `Shanghai_T1DM/`: `16` Excel (`12 .xls`, `4 .xlsx`) + `1` `.DS_Store` (`6,148` bytes).
  - `Shanghai_T2DM/`: `109` Excel (`89 .xls`, `20 .xlsx`).
  - Root `data/raw/`: `2` summary workbooks (`.xlsx`).

## 5. CGM Availability
- `125 / 125` sessions (`112` unique patients: `12` T1DM, `100` T2DM) contain continuous `mg/dL` CGM time series (`128,157` valid readings; `15,695` T1DM + `112,462` T2DM).
- Nominal sampling interval: **`15.0` minutes** across every file (range `15.0`–`60.0` min; `12` total gaps `>15 min` across `7` sessions).
- Recording duration: `89.0`–`334.5` hours in T1DM; `61.5`–`334.5` hours in T2DM.

## 6. Additional Input Availability
- **Available on CGM timestamps:** Free-text meal descriptions (`125/125` sessions), subcutaneous insulin text (`67/125`), CSII bolus (`45/125` numeric), CSII basal (`44/125` numeric), IV insulin (`10/125` real), oral agents (`100/125`), CBG spot checks (`108/125`), blood ketone (`13/125`).
- **Available in summary workbooks (static per visit):** Demographics, diabetes type/duration, complications, medications, and single-point lab measurements (`125/125` exact ID match).
- **Unavailable:** Carbohydrate intake (grams), physical activity / exercise, sleep, heart rate, stress.

## 7. Data Quality Issues
- `5` distinct column header variants in T2DM (Chinese headers, missing commas/units) and `1` mismatched Excel sheet tab name.
- `13` missing CGM rows (`0.01%` overall, concentrated in `T2_P030_V0` during a sensor replacement with `~899.99s` timestamp jitter afterward).
- `485` CGM readings clipped at the `39.6 mg/dL` sensor floor.
- `880` meal placeholder strings (`"data not available"` / `"未记录"`), `15` non-numeric cells in CSII columns (`"temporarily suspend insulin delivery"`, `"acarbose 50 mg"`), `1` stray header string in `Insulin dose - i.v.`, and `"/"` missing markers in summary workbooks.

## 8. Glucose-Only (Model A) Feasibility
- **Feasible (High confidence):** All `112` patients / `125` sessions have clean 15-minute CGM data spanning `2.56`–`13.94` days each, supporting 30-min (`+2` steps) and 60-min (`+4` steps) forecasting.

## 9. Multi-Input (Model B) Feasibility
- **Conditionally feasible (Moderate confidence):** Meal descriptions and medication/insulin fields are timestamp-aligned to the 15-min CGM grid, but require deterministic text parsing, cannot supply carbohydrate grams or physical activity, and insulin is only recorded in `64/109` (`58.7%`) T2DM sessions (`80/125` sessions total have both real meals and valid insulin).

## 10. Important Limitations
- 15-min sampling reduces temporal resolution (`2` steps = 30 min, `4` steps = 60 min) relative to 5-min CGM systems.
- Multi-visit patients (`10` patients, `23` sessions) require strict patient-disjoint splitting by base ID.
- T1DM (`12` patients) vs T2DM (`100` patients) cohort imbalance requires stratified evaluation.
- Academic research prototype only; no clinical validation or dosing advice.

## 11. Recommended Next Steps (Phase 3 — Not Started)
1. Update `requirements.txt` with `openpyxl`, `xlrd>=2.0.1`, `pyyaml`, `python-dotenv`, `pytest`, `httpx`.
2. Build schema-normalizing `ShanghaiT1DM` / `ShanghaiT2DM` adapters in `src/data/adapters/` handling all 5 header variants, legacy `.xls`, `"/"` markers, and sheet-index-0 reading.
3. Parameterize `configs/data.yaml` for 15-minute sampling (`horizon_steps: [2, 4]`, configurable lookback e.g. `24` steps = 6 hours or `48` steps = 12 hours).
4. Define Model A (CGM + known calendar time) and Model B (CGM + parsed meal/insulin/oral-agent features + static baseline) with patient-disjoint splits (`base_id`).

## 12. Unresolved Questions
1. Should Model B be trained and evaluated on the full `125`-session cohort (using explicit zero/missingness indicators for the `45` non-insulin T2DM sessions) or restricted to the `80`-session insulin-treated subset?
2. Should Phase 3 evaluate T1DM and T2DM jointly (with `diabetes_type` static feature + stratified metrics) or train cohort-specific models?
3. What lookback window length (e.g., 2h = `8` steps, 6h = `24` steps, or 12h = `48` steps) should be selected as the primary baseline?
4. Confirm exact upstream Figshare/publication citation and license text for `DATASETS.md`.

---

## Verification Results
- **Inspection script:** `.\.venv\Scripts\python.exe scripts/inspect_datasets.py` exited `0`, inventorying `128` files, `125` sessions, `112` unique patients, `125/125` summary matches, and generating `3` CSVs + `6` PNG visualizations.
- **Unit tests:** `.\.venv\Scripts\python.exe -m pytest tests/unit/test_dataset_inspection.py -v` passed `6 / 6` tests in `8.11s` using synthetic fixtures only.
