# Phase 4A — Summary Report

## 1. Objective & Strict Scope Compliance

Phase 4A replaced the prior LSTM-first baseline plan with a **zero-shot pretrained Amazon Chronos-2 (`amazon/chronos-2`)** experiment evaluated head-to-head against a **Persistence baseline** on the existing Phase 3 / Phase 3.1 strict Model A (`cgm_mg_dl` only) ShanghaiT1DM and ShanghaiT2DM test partition.

Compliance verification:
- **Zero-shot only:** No fine-tuning, LoRA, gradient updates, or training performed on `train` or `val`.
- **Strict Model A policy:** Univariate CGM input `(N, L, 1)` only (`cgm_mg_dl`); meals, insulin, oral medications, demographics, timestamps, and patient/session IDs excluded from `X`.
- **Patient-disjoint evaluation:** `0` patient overlap across train (`78` patients / `90,606` windows), validation (`17` / `18,077`), and test (`17` / `16,897`).
- **No Phase 4B / API / frontend leakage:** FastAPI endpoints, React UI, and Model B pipelines remain untouched.

## 2. Implemented Deliverables

- **Configuration:** [`configs/chronos2.yaml`](../../configs/chronos2.yaml)
- **Models & Evaluation Code:**
  - [`src/models/persistence.py`](../../src/models/persistence.py) — `PersistenceBaseline`
  - [`src/models/chronos2_forecaster.py`](../../src/models/chronos2_forecaster.py) — `Chronos2ZeroShotForecaster` wrapping `Chronos2Pipeline` (`cross_learning=False`, `0.5` median extraction at indices `[1, 3]`)
  - [`src/evaluation/data_loader.py`](../../src/evaluation/data_loader.py) — integrity checks and Model A split / context-length loaders
  - [`src/evaluation/metrics.py`](../../src/evaluation/metrics.py) — MAE, RMSE, MSE, Bias (`y_pred - y_true`), R², cohort, per-patient, and glycemic-zone breakdowns
  - [`src/evaluation/evaluate.py`](../../src/evaluation/evaluate.py) — paired comparison orchestration
  - [`src/evaluation/plotting.py`](../../src/evaluation/plotting.py) — 5 diagnostic chart builders
- **Runnable Scripts:**
  - [`scripts/run_persistence.py`](../../scripts/run_persistence.py)
  - [`scripts/run_chronos2_zero_shot.py`](../../scripts/run_chronos2_zero_shot.py)
  - [`scripts/evaluate_phase4a.py`](../../scripts/evaluate_phase4a.py)
- **Tests:**
  - [`tests/unit/test_phase4a_models_and_metrics.py`](../../tests/unit/test_phase4a_models_and_metrics.py)
  - [`tests/integration/test_phase4a_evaluation.py`](../../tests/integration/test_phase4a_evaluation.py)
- **Reports & Charts (`reports/phase_4a/`):**
  - `DATA_INTEGRITY_REPORT.md`, `PERSISTENCE_BASELINE_REPORT.md`, `CHRONOS2_ZERO_SHOT_REPORT.md`, `MODEL_COMPARISON_REPORT.md`, `UNRESOLVED_ISSUES.md`, and `visualizations/*.png`.

## 3. Headline Results (`model_a_full` Test Split, N = 16,897)

| Model | Lookback | 30m MAE | 30m RMSE | 30m R² | 60m MAE | 60m RMSE | 60m R² | Runtime (CPU) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | 16 steps (240m) | 10.718 | 16.172 | 0.9244 | 18.199 | 27.098 | 0.7869 | 0.0005s |
| **Chronos-2 (Zero-Shot)** | 16 steps (240m) | **10.094** | **15.320** | **0.9321** | **17.703** | **26.820** | **0.7912** | 228.25s |

In the secondary context-length sensitivity experiment, extending lookback to **64 steps (960 min / 16h, N = 15,742)** lowered Chronos-2 zero-shot errors further to **`9.737 mg/dL` 30m MAE** (vs. Persistence `10.657`) and **`17.458 mg/dL` 60m MAE** (vs. Persistence `18.180`), with T1DM 60m MAE improving to `16.877` (vs. `18.101`).

## 4. Next Phase Readiness Gate

Phase 4A establishes that pretrained `amazon/chronos-2` outperforms naive persistence zero-shot on univariate CGM forecasting while revealing concrete improvement targets for **Phase 4B (fine-tuning)** upon user approval:
1. Reduce `-1.089 mg/dL` negative 60-minute median bias (especially in `>180 mg/dL` hyperglycemia and T1DM trajectories).
2. Compare `16`-step (`4h`) vs. `64`-step (`16h`) fine-tuning context lengths cleanly on paired training/validation/test partitions.
