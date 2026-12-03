# Phase 4B — Validation Report

> [!NOTE]
> Validation metrics below come exclusively from the `17` unseen validation patients (`N = 18,077` windows) used for checkpoint selection (`eval_loss`), kept strictly separate from the locked `17`-patient test set (`N = 16,897`). This is an offline research evaluation, not clinical validation.

## 1. Validation Partition & Selection Policy

- **Validation Cohort:** `17` patients (`2` T1DM = `1,754` windows; `15` T2DM = `16,323` windows; `18` sessions; `18` continuous gap-free segments; `18,077` sliding `20`-step windows).
- **Disjointness:** `0` patient overlap with `78` training patients or `17` locked test patients.
- **Checkpoint Selection Metric:** Quantile validation loss (`eval_loss`) evaluated every `100` steps inside `Chronos2Pipeline.fit()`, selecting `checkpoint-500` (`eval_loss = 1.81367`).

## 2. Chronos-2 LoRA Validation Performance (`N = 18,077` Windows)

Evaluated via [`scripts/evaluate_phase4b.py`](../../scripts/evaluate_phase4b.py) (`--eval-validation`) and cross-verified against Colab `training_run.json` (`val_metrics` identical to `<1e-6` `mg/dL`):

| Scope | Horizon | Samples | MAE (mg/dL) | RMSE (mg/dL) | MSE (mg/dL²) | Mean Bias (mg/dL) | R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | **30m** | 18,077 | 11.624 | 17.432 | 303.866 | -0.151 | 0.8952 |
| **Overall** | **60m** | 18,077 | 20.659 | 30.902 | 954.933 | -1.264 | 0.6707 |
| **T1DM (`n = 2` pts)** | **30m** | 1,754 | 15.927 | 22.304 | 497.468 | -1.008 | 0.9250 |
| **T1DM (`n = 2` pts)** | **60m** | 1,754 | 30.415 | 41.862 | 1,752.402 | -2.651 | 0.7351 |
| **T2DM (`n = 15` pts)** | **30m** | 16,323 | 11.162 | 16.824 | 283.062 | -0.058 | 0.8839 |
| **T2DM (`n = 15` pts)** | **60m** | 16,323 | 19.611 | 29.483 | 869.240 | -1.115 | 0.6438 |

- **Observation on Validation vs. Test Levels:** Higher absolute validation MAE/RMSE relative to locked test (`11.624` vs. `9.890` at 30m) reflects greater glycemic variability among validation patients (e.g., validation T1DM patients `T1_76df0546` at `30.62` 60m MAE and `T1_93eb760e` at `29.93`, and `T2_e410c2b4` at `24.83`). Persistence and Zero-Shot baselines were not separately computed on the validation split because model selection relied solely on Chronos-2 quantile `eval_loss`.
