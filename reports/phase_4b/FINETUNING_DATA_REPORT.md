# Phase 4B — Fine-Tuning Data Report

## 1. Implementation Plan & Sampling Verification

1. **Continuous Series Reconstruction ([chronos2_finetune_data.py](../../src/data/chronos2_finetune_data.py)):**
   - Source: `data/interim/model_a_aligned.csv` (strictly `cgm_mg_dl` only; no meal, insulin, medication, demographic, calendar, or identifier features passed to the model).
   - Rows with `segment_id < 0` or missing CGM readings are excluded; remaining observations are grouped by `(pseudo_session_id, segment_id)` and sorted chronologically so **no series ever crosses a patient boundary, session boundary, or invalid gap**.
   - Uniform `15.0`-minute spacing verified across all segments (`max_dt_err = 0.0` minutes).
2. **Four-Step Future Target Construction inside `Chronos2Dataset`:**
   - Inspection of installed `chronos-forecasting==2.3.2` (`Chronos2Dataset`, `DatasetMode.TRAIN`) confirmed that setting `context_length=16`, `min_past=16`, and `prediction_length=4` filters continuous series to `length >= 20` and samples random anchor indices `slice_idx in [16, len - 4]`.
   - Every training draw yields `context` shape `(B, 16)` (`t-225m .. t=0`) and `future_target` shape `(B, 4)` (`+15m, +30m, +45m, +60m`), where step `2` (index `1`) = `+30m` and step `4` (index `3`) = `+60m`.
3. **Validation Window Construction (Critical Inspection Finding):**
   - Inspection of `Chronos2Pipeline.fit()` and `Chronos2Dataset` revealed that `DatasetMode.VALIDATION` evaluates only the **final** `slice_idx = len - 4` window of each sequence in `validation_inputs`.
   - Passing only `18` long validation segments would evaluate just `18` windows (`< 0.1%` of validation anchors). Therefore, `prepare_phase4b_data.py` supplies all **`18,077` contiguous 20-step (`16 + 4`) sliding validation windows** (`shape=(18077, 1, 20)`), verified row-for-row against Phase 3 `val.npz` (`X` and `[+30m, +60m]` targets match within `atol=1e-4`), ensuring validation loss reflects all `17` validation patients evenly.

## 2. Verified Dataset Statistics (`phase4b_data_summary.json`)

| Partition | Continuous Series (`>= 20` steps) | Patients (T1DM / T2DM) | Sessions | Total CGM Points | Eligible `(16+4)` Windows | Length Min / Median / Max (IQR) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Train** | 92 | 78 (8 / 70) | 87 | 92,354 | 90,606 | 52 / 1,219 / 1,339 (718–1,333) |
| **Validation** | 18 | 17 (2 / 15) | 18 | 18,419 | 18,077 | 387 / 1,214 / 1,339 (711–1,329) |
| **Test (Locked)** | — | 17 (2 / 15) | 20 | — | 16,897 | Verified in Phase 4A (`test.npz`) |

- **Patient Disjointness Verification:** `pseudo_patient_overlap = 0`, `base_patient_overlap = 0` (`patient_id` stripping `_V\d+`). Zero test patients appear in `train_series` or `val_windows`.
- **`Chronos2Dataset` Runtime Batch Check (`batch_size=8`, `seed=42`):**
  - `train_batch_context_shape`: `[8, 16]`
  - `train_batch_target_shape`: `[8, 4]`
  - `val_batch_context_shape`: `[8, 16]`
  - `val_batch_target_shape`: `[8, 4]`
- **De-Identified Export Bundle (Gitignored):** `data/processed/phase_4b/{train_series.npz, val_windows.npz, val_metadata.csv, segment_manifest.csv, phase4b_data_summary.json}`.
