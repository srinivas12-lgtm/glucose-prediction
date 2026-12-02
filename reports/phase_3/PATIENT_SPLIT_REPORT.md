# Patient-Level Data Splitting Report (Phase 3)

## 1. Split Strategy & Reproducibility

Implemented in [splitting.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/splitting.py):
- **Grouping unit:** Unique base patient `(cohort, patient_id)` so all visits (`_0`, `_1`, `_2`) of any multi-visit patient remain strictly in one split.
- **Stratification:** Stratified by `cohort` (`T1DM` and `T2DM`) using proportional `70%` / `15%` / `15%` patient counts.
- **Determinism:** Fixed seed `42` (`numpy.random.default_rng(42)`).
- **Overlap verification:** `verify_zero_patient_overlap()` asserts zero intersection across `(train, val, test)` both by `(cohort, patient_id)` and by `patient_id` alone.
- **Feature exclusion:** `patient_id` and `pseudo_patient_id` are stored strictly in traceability metadata and excluded from Model A and Model B input tensors.
- **Privacy:** Only pseudonymous IDs (`T1_<hash>`, `T2_<hash>`) are saved in `data/interim/patient_splits.csv` and `data/processed/*/metadata.csv`.

---

## 2. Verified Split Counts (Full Cohort: `112` Patients, `125` Sessions)

| Split | Cohort | Base Patients | Sessions | Multi-Visit Patients Kept Intact |
|---|---|---:|---:|---:|
| `train` | `T1DM` | 8 | 10 | 1 (`3` sessions together) |
| `train` | `T2DM` | 70 | 77 | 6 |
| `val` | `T1DM` | 2 | 2 | 0 |
| `val` | `T2DM` | 15 | 16 | 1 |
| `test` | `T1DM` | 2 | 4 | 1 (`3` sessions together) |
| `test` | `T2DM` | 15 | 16 | 1 |
| **Total** | **All** | **112** | **125** | **10** |

---

## 3. Matched-Cohort Split Counts (`71` Patients, `80` Sessions w/ Insulin Logs)

| Split | Cohort | Base Patients | Sessions | Sequences (`lookback=240m`) |
|---|---|---:|---:|---:|
| `train` | `T1DM` | 8 | 10 | 10,794 |
| `train` | `T2DM` | 43 | 46 | 43,199 |
| `val` | `T1DM` | 2 | 2 | 1,754 |
| `val` | `T2DM` | 7 | 8 | 6,426 |
| `test` | `T1DM` | 2 | 4 | 2,824 |
| `test` | `T2DM` | 9 | 10 | 7,595 |
| **Total** | **All** | **71** | **80** | **72,592** |

- **Patient overlap across train/val/test:** **`0`** (verified programmatically).
