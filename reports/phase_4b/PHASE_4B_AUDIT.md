# Phase 4B — Evaluation Audit Report

> [!NOTE]
> Research Prototype Only: Metrics below measure out-of-sample regression accuracy on a historical Chinese CGM dataset (ShanghaiT1DM / ShanghaiT2DM, with `n = 2` T1DM test patients). Nothing in this audit establishes clinical validity, safety, or readiness for clinical deployment.

## 1. Audit Scope & Execution Integrity

This audit verified the downloaded Google Colab `chronos2_lora` checkpoint (`models/phase_4b/`), evaluation scripts, split integrity, test anchor alignment, generated predictions (`data/processed/phase_4b/predictions/`), and existing reports without modifying model code, training configuration, datasets, or checkpoints.

### 1.1 Trained Checkpoint Provenance & Parity
- **Training Run Record:** `models/phase_4b/phase4b_chronos2_lora_adapter/training_run.json` and `models/phase_4b/chronos2_lora/trainer_state.json`.
- **Hardware & Runtime:** NVIDIA `Tesla T4` GPU (`torch==2.14.1+cu130`, `chronos==2.3.2`, `peft==0.22.0`, `transformers==5.25.0`, `accelerate==1.16.0`), `500` optimization steps, `batch_size=8`, `elapsed_seconds=757.36s` (`train_runtime=747.02s`).
- **LoRA Activation:** `1,206,912` trainable / `120,684,576` total parameters (`1.0001%`), `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, adapter weights `4,854,584` bytes (`adapter_model.safetensors`).
- **Best Validation Checkpoint:** `checkpoint-500` (`best_eval_loss = 1.81367` on all `18,077` validation windows; monotonic decrease across `100` -> `500`: `1.8362`, `1.8260`, `1.8188`, `1.8154`, `1.8137`).
- **SHA-256 Verification:** `models/phase_4b/chronos2_lora/adapter_model.safetensors` matches `models/phase_4b/phase4b_chronos2_lora_adapter/chronos2_lora/adapter_model.safetensors` and `checkpoint-500/adapter_model.safetensors` identically (`True`), and differs from `smoke_test/` (`False`).

## 2. Script Inspection (`scripts/evaluate_phase4b.py` & `src/evaluation/phase4b_evaluator.py`)

- **Path Clarification:** `scripts/phase4b_evaluator.py` does not exist; the evaluator module lives at [`src/evaluation/phase4b_evaluator.py`](../../src/evaluation/phase4b_evaluator.py), invoked by [`scripts/evaluate_phase4b.py`](../../scripts/evaluate_phase4b.py).
- **Verified Behavior in `evaluate_phase4b.py`:**
  - Loads locked test split (`model_a_full/test.npz` + `metadata.csv`) via `load_model_a_processed_split` (`N = 16,897`, `16` lookback steps, `cgm_mg_dl` only).
  - Loads Phase 4A Persistence and Zero-Shot test `.npz` predictions directly, and runs `Chronos2ZeroShotForecaster` on the merged `chronos2_lora` adapter (`prediction_length=4`, `0.5` median quantile, horizon indices `[1, 3]` -> `+30m` / `+60m`, `cross_learning=False`, `99.61s` CPU inference runtime).
  - Evaluates raw, unclipped primary metrics + `1,000`-resample patient-cluster bootstrap 95% CIs + separate nonnegative clamping experiment + constraint audit.
  - Supports `--eval-validation` to compute validation 30m/60m MAE & RMSE on `model_a_full/val.npz`.
  - `--reuse-predictions` is hardened (Phase 4B.3): fails fast with `FileNotFoundError` when NPZs are missing (never falls back to fresh inference), enforces required NPZ keys (`y_pred`, `y_true`), exact shape and `np.array_equal(y_true, test_split.y)`, `adapter_dir`/`test_integrity`/optional `adapter_sha256`/`anchor_hash`/`model_config` provenance checks, paired optional quantile consistency (`q_low`/`q_high`), validation provenance gating, and distinct `predictions_reused` + `historical_elapsed_seconds_lora_inference` reporting while keeping `y_pred_full_steps` intact.

## 3. Validation Results vs. Locked Test Results

Both validation and locked-test results exist in `data/processed/phase_4b/predictions/phase4b_evaluation_summary.json` under strictly separate keys (`validation_metrics` vs. `metrics`):

- **Validation Set (`N = 18,077` windows across `17` validation patients: `2` T1DM = `1,754`, `15` T2DM = `16,323`):**
  - **Chronos-2 LoRA (`checkpoint-500`):**
    - `30m`: MAE = **`11.624`**, RMSE = **`17.432`**, Bias = `-0.151`, R² = `0.8952`
    - `60m`: MAE = **`20.659`**, RMSE = **`30.902`**, Bias = `-1.264`, R² = `0.6707`
    - T1DM (`n=2`): `30m` MAE `15.927` / RMSE `22.304` / R² `0.9250`; `60m` MAE `30.415` / RMSE `41.862` / R² `0.7351`
    - T2DM (`n=15`): `30m` MAE `11.162` / RMSE `16.824` / R² `0.8839`; `60m` MAE `19.611` / RMSE `29.483` / R² `0.6438`
  - *Cross-check:* Matches `val_metrics` recorded independently in Colab `training_run.json` (`11.6243`, `17.4317`, `20.6594`, `30.9020`).
  - *Audit Note:* Validation metrics are numerically higher than locked-test metrics because the `17` validation patients exhibit higher baseline glycemic variability; `evaluate_phase4b.py --eval-validation` did not compute Persistence or Zero-Shot baselines on the validation split.

- **Locked Test Set (`N = 16,897` windows across `17` test patients: `2` T1DM = `2,824`, `15` T2DM = `14,073`):**
  - Evaluated across Persistence, Chronos-2 Zero-Shot, and Chronos-2 LoRA on identical test anchors; full overall, subgroup, and per-patient numbers appear in [`FINAL_TEST_COMPARISON.md`](FINAL_TEST_COMPARISON.md).

## 4. Anchor Identity, Split Disjointness & Metric Completeness

| Audit Check | Verification Method | Result |
| :--- | :--- | :--- |
| **Identical Test Anchors (`N = 16,897`)** | Direct comparison of `.npz` `y_true` vs. `test.npz["y"]` (`P`, `ZS`, `LoRA`) | **PASSED** (`max_abs_diff = 0.0` across all 3 models; shape `(16897, 2)`) |
| **Patient-Disjoint Partitions** | `metadata.csv` cross-split grouping + Phase 4B manifest audit | **PASSED** (`0` overlap across `78` train / `17` val / `17` test patients) |
| **Metrics (`MAE`, `RMSE`, `MSE`, `Bias`, `R²`)** | Inspected `metrics` & `validation_metrics` JSON blocks | **PASSED** (all metrics computed separately at `30m` & `60m`) |
| **Per-Patient Locked Test Coverage** | Counted entries & `sufficient_samples` in `by_patient` | **PASSED** (all `17` test patients reported; `n = 228..2,162`) |
| **T1DM vs. T2DM Subgroup Metrics** | Inspected `by_cohort` for all 3 models + documented `n = 2` T1DM limit | **PASSED** (`2,824` T1DM across `2` patients; `14,073` T2DM across `15` patients) |
| **95% Patient-Cluster Bootstrap CIs** | Inspected `bootstrap_ci` (`1,000` patient resamples, `seed = 42`) | **PASSED** (available for all 3 models + paired `LoRA - Zero-Shot` deltas) |

## 5. Audit of Negative & Below-Sensor-Floor Predictions (`33,794` Values)

- **Negative Predictions (`< 0 mg/dL`):**
  - Persistence: `0` (min `39.60`, max `419.40`).
  - Chronos-2 Zero-Shot: `6` (`1` at 30m min `-5.50`, `5` at 60m min `-22.72`; max `506.24`).
  - Chronos-2 LoRA: `6` (`1` at 30m min `-0.91`, `5` at 60m min `-16.60`; max `503.70`).
- **Sensor-Floor (`39.6 mg/dL`) Precision Finding & Phase 4B.3 Remediation:**
  - Initially, `phase4b_evaluator.py` cast `y_pred` to `float64` and compared `arr < 39.6`, miscounting exact `float32(39.6)` (`39.599998474121094`) values (`392` Persistence, `234` Zero-Shot, `265` LoRA).
  - **Fixed in Phase 4B.3:** Updated `compute_prediction_constraint_stats` to evaluate consistently in `float32` (`np.float32(39.6)`), giving exact strictly-below-floor counts across `33,794` predictions: Persistence **`0`**, Chronos-2 Zero-Shot **`190`** (`79` at 30m, `111` at 60m), and Chronos-2 LoRA **`221`** (`98` at 30m, `123` at 60m).
- **Separate Nonnegative Clamping Experiment (`np.maximum(y_pred, 0.0)` on LoRA):**
  - Raw primary metrics (`9.8896` 30m MAE, `17.4788` 60m MAE) change negligibly when clamping the `6` negative values (`9.8896` 30m MAE, `17.4765` 60m MAE). Raw predictions were correctly preserved for all primary comparisons.

## 6. Inventory of Canonical Reports & Phase 4B.3 Cleanup

### 6.1 Canonical Phase 4B Reports (`reports/phase_4b/`)
- [`PHASE_4B_SUMMARY.md`](PHASE_4B_SUMMARY.md), [`PHASE_4B_AUDIT.md`](PHASE_4B_AUDIT.md), [`FINETUNING_DATA_REPORT.md`](FINETUNING_DATA_REPORT.md), [`LORA_CONFIGURATION_REPORT.md`](LORA_CONFIGURATION_REPORT.md), [`TRAINING_REPORT.md`](TRAINING_REPORT.md), [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md), [`FINAL_TEST_COMPARISON.md`](FINAL_TEST_COMPARISON.md), and [`UNRESOLVED_ISSUES.md`](UNRESOLVED_ISSUES.md).
- Supporting phases: `reports/phase_4a/*` (untouched), `reports/phase_4b_1/PHASE_4B_1_CORRECTION_REPORT.md`, and `reports/phase_4b_2/PHASE_4B_2_CORRECTION_REPORT.md`.
- `reports/phase_4b/visualizations/`: All **7 of 7** PNGs verified present (`mae_comparison_3way.png`, `rmse_comparison_3way.png`, `actual_vs_predicted_3way.png`, `error_distribution_3way.png`, `representative_trajectories_3way.png`, `per_patient_comparison_3way.png`, and `training_validation_loss.png`).

### 6.2 Audit Resolution Summary & Remaining Optional Items
1. **Resolved — `training_validation_loss.png` Generated:** Generated via `--training-json models/phase_4b/phase4b_chronos2_lora_adapter/training_run.json` while keeping raw `.npz` predictions untouched (`NPZ_HASH_UNCHANGED=True`).
2. **Resolved — Float32 Sensor-Floor Precision Fix:** `compute_prediction_constraint_stats` now uses consistent `float32` comparisons (`Persistence=0`, `Zero-Shot=190`, `LoRA=221`).
3. **Resolved — Duplicate Reports Consolidated:** Consolidated root `FINAL_TEST_COMPARISON.md` and `PHASE_4B_AUDIT.md` into canonical `reports/phase_4b/` locations and removed the root duplicates.
4. **Resolved — `--reuse-predictions` Hardened:** Strict `FileNotFoundError`, NPZ schema/shape/`y_true` exact checks, provenance verification, and unit test coverage verified in [`tests/unit/test_phase4b_reuse_predictions.py`](../../tests/unit/test_phase4b_reuse_predictions.py).
5. **Remaining Optional Item — Validation Baselines:** `--eval-validation` evaluated `Chronos-2 LoRA` alone on `val` (`N = 18,077`); Persistence and Zero-Shot validation baselines remain optional exploratory additions.
6. **Next Step:** Review the Phase 4B.3 diff and visualizations before deciding whether to commit/push and proceed to Phase 4C.
