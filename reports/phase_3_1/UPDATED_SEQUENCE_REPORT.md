# Updated Sequence Generation & Matched-Cohort Report (Phase 3.1)

## 1. Regenerated Sequence Datasets (`lookback = 240` min / `16` Nominal 15-min Steps)

| Bundle | `X` Shape | `y` Shape | `train` | `val` | `test` | Sessions / Patients |
|---|---|---|---:|---:|---:|---:|
| `model_a_full` | `(125580, 16, 1)` | `(125580, 2)` | 90,606 | 18,077 | 16,897 | 125 / 112 |
| `model_a_matched` | `(72592, 16, 1)` | `(72592, 2)` | 53,993 | 8,180 | 10,419 | 80 / 71 |
| `model_b_matched` | `(72592, 16, 65)` | `(72592, 2)` | 53,993 | 8,180 | 10,419 | 80 / 71 |

## 2. Cohort & Target Integrity Checks

- **Sequence counts unchanged:** Removing `session_has_any_insulin_log` and `cgm_is_sensor_floor` changed the feature channel dimension of `model_b_matched` from `19` to **`65`** without dropping any sequence (`72,592` sequences preserved), because all target definitions, patient splits (`seed=42`), gap boundaries, and `240`-minute lookback rules remained unchanged.
- **Lookback candidates (`60, 120, 240, 360, 720` min):** Identical sequence counts and retention percentages to Phase 3 (`97.99%` full, `97.76%` matched at `240` min).
- **Matched-cohort parity:** `build_matched_cohort_bundles()` verified 100% row-for-row identity of `pseudo_patient_id`, `session_id`, `anchor_timestamp`, `split`, and `y` targets between `model_a_matched` and `model_b_matched`, and `X[:, :, 0]` (`cgm_mg_dl`) is identical across both.
- **Patient-disjoint splits:** `0` patient overlap across `train` (`78` patients), `val` (`17`), and `test` (`17`).
