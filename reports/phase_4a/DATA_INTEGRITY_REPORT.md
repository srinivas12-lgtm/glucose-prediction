# Phase 4A — Data Integrity Report

## 1. Purpose

This report verifies the Phase 3 and Phase 3.1 strict Model A (`cgm_mg_dl` only) processed dataset artifacts, array shapes, timestamp horizon alignment, feature policy compliance, and patient-disjoint partitioning prior to Persistence baseline and Chronos-2 zero-shot evaluation.

## 2. Verified Model A Feature Policy & Shapes

- **Source directory:** `data/processed/model_a_full/` (with aligned session source at `data/interim/model_a_aligned.csv`).
- **Configuration (`configs/data.yaml`):**
  - `sampling.nominal_interval_minutes`: `15.0`
  - `sampling.max_gap_minutes`: `15.05`
  - `sequence.lookback_minutes`: `240`
  - `sequence.lookback_steps`: `16`
  - `forecast.horizons_minutes`: `[30, 60]`
  - `forecast.nominal_horizon_steps`: `[2, 4]`
  - `splitting.strategy`: `patient_disjoint_stratified_by_cohort` (`seed=42`, `train=0.70`, `val=0.15`, `test=0.15`)
- **Strict Model A feature schema:**
  - Included input: `cgm_mg_dl` (`C = 1`)
  - Excluded inputs: meals/food descriptions, insulin, oral medications, demographics, raw/pseudo patient IDs, session IDs, calendar/time-of-day encodings, missingness/sensor-floor flags (`cgm_status`, `cgm_is_sensor_floor` are confined to metadata and excluded from `X`).
- **Verified `.npz` Shapes & Data Types:**
  - `train.npz`: `X` `(90606, 16, 1)` `float32`, `y` `(90606, 2)` `float32`
  - `val.npz`: `X` `(18077, 16, 1)` `float32`, `y` `(18077, 2)` `float32`
  - `test.npz`: `X` `(16897, 16, 1)` `float32`, `y` `(16897, 2)` `float32`
  - **Combined sequences:** `125,580` across `112` base patients and `125` sessions (`manifest.json`).

## 3. Partitioning & Leakage Checks

All splits were checked via `src/evaluation/data_loader.py`:

| Split | Samples (`N`) | Patients | Sessions | T1DM Samples | T2DM Samples | `X` Min–Max (mg/dL) | `y` Min–Max (mg/dL) | NaN Count (`X` / `y`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `train` | 90,606 | 78 | 87 | 10,794 | 79,812 | 39.6 – 475.2 | 39.6 – 475.2 | 0 / 0 |
| `val` | 18,077 | 17 | 18 | 1,754 | 16,323 | 39.6 – 406.8 | 39.6 – 406.8 | 0 / 0 |
| `test` | 16,897 | 17 | 20 | 2,824 | 14,073 | 39.6 – 419.4 | 39.6 – 419.4 | 0 / 0 |

- **Cross-split patient overlap (`pseudo_patient_id` across `metadata.csv`):** `0` patients appear in more than one split.
- **Cross-split base patient overlap (`patient_id` stripping `_V\d+` in `data/interim/model_a_aligned.csv`):** `0` base patients appear in more than one split.
- **Zero-shot evaluation split policy:** Both Persistence baseline and Chronos-2 zero-shot evaluation run exclusively on the locked `test` split (`16,897` windows across `17` unseen patients: `2` T1DM, `15` T2DM). `train` and `val` are left untouched in Phase 4A.

## 4. Target Horizon & Metadata Alignment

- **`test.npz` vs `metadata.csv` alignment:** Row counts match (`16,897 == 16,897`), and maximum absolute difference between `y[:, 0]` and `target_30m_mg_dl` is `0.0` mg/dL, and between `y[:, 1]` and `target_60m_mg_dl` is `0.0` mg/dL.
- **Exact target timestamp deltas:**
  - `target_30m_timestamp - anchor_timestamp`: min `30.0` minutes, max `30.0` minutes across all train, val, and test rows.
  - `target_60m_timestamp - anchor_timestamp`: min `60.0` minutes, max `60.0` minutes across all train, val, and test rows.
- **Sensor floor preservation:** Lower bound `39.6 mg/dL` (`2.2 mmol/L * 18`) is preserved without artificial clipping or cross-gap interpolation.

## 5. Alternative Context-Length Test Splits (Secondary Experiment)

Using `src/data/sequence_generator.generate_sequences` on `split == "test"` rows of `data/interim/model_a_aligned.csv` (preserving identical `15.0`-minute contiguous-segment rules and `0` cross-split base-patient leakage):

| Lookback Steps | Lookback Window | Valid Test Sequences | Patients | Sessions | T1DM Samples | T2DM Samples |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 240 min (4h) | 16,897 | 17 | 20 | 2,824 | 14,073 |
| 32 | 480 min (8h) | 16,497 | 17 | 20 | 2,744 | 13,753 |
| 64 | 960 min (16h) | 15,742 | 17 | 20 | 2,598 | 13,144 |

Note: Primary baseline vs. Chronos-2 comparisons are strictly restricted to the canonical `16`-step (`16,897`-sample) `test.npz` split. Longer context windows (`32`, `64`) evaluate slightly fewer anchors because anchors near the start of contiguous CGM segments lack `32` or `64` uninterrupted prior readings.
