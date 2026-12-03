# Phase 4B — Final Locked-Test Comparison (Persistence vs. Zero-Shot vs. Chronos-2 LoRA)

> [!IMPORTANT]
> **Strictly Locked Test Results Only (`N = 16,897` windows, `17` unseen test patients across `20` sessions; `0` overlap with `78` training or `17` validation patients):** All figures in this document measure out-of-sample retrospective performance on `data/processed/model_a_full/test.npz` using identical test anchors across all three models (`max abs diff = 0.0` vs. ground truth). Validation metrics (`N = 18,077`, LoRA `30m MAE = 11.624`, `60m MAE = 20.659`) are kept separate in [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) and [`PHASE_4B_AUDIT.md`](PHASE_4B_AUDIT.md). This is research evaluation, **not** clinical validation or deployment approval.

## 1. Overall Locked-Test Comparison (`N = 16,897` Identical Anchors)

Point forecasts use exact `0.5` median quantile predictions (`step 2` = `+30m`, `step 4` = `+60m`), kept raw and unclipped. Mean prediction bias = `mean(y_pred - y_true)`. Active checkpoint `models/phase_4b/chronos2_lora/adapter_model.safetensors` matches Colab GPU `checkpoint-500` by SHA-256.

| Horizon | Model | MAE (mg/dL) | RMSE (mg/dL) | MSE (mg/dL²) | Mean Bias (mg/dL) | R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **30m** | **Persistence Baseline** | 10.718 | 16.172 | 261.534 | +0.087 | 0.9244 |
| **30m** | **Chronos-2 Zero-Shot** | 10.094 | 15.320 | 234.717 | -0.203 | 0.9321 |
| **30m** | **Chronos-2 LoRA (`checkpoint-500`)** | **9.890** | **15.053** | **226.581** | -0.214 | **0.9345** |
| **60m** | **Persistence Baseline** | 18.199 | 27.098 | 734.298 | +0.183 | 0.7869 |
| **60m** | **Chronos-2 Zero-Shot** | 17.703 | 26.820 | 719.321 | -1.089 | 0.7912 |
| **60m** | **Chronos-2 LoRA (`checkpoint-500`)** | **17.479** | **26.590** | **707.027** | -1.151 | **0.7948** |

- **30m Gain (`LoRA` vs. `Zero-Shot`):** `-0.204 mg/dL` MAE (`-2.02%`), `-0.268 mg/dL` RMSE (`-1.75%`); vs. Persistence: `-0.828 mg/dL` MAE (`-7.73%`), `-1.119 mg/dL` RMSE (`-6.92%`).
- **60m Gain (`LoRA` vs. `Zero-Shot`):** `-0.225 mg/dL` MAE (`-1.27%`), `-0.230 mg/dL` RMSE (`-0.86%`); vs. Persistence: `-0.721 mg/dL` MAE (`-3.96%`), `-0.508 mg/dL` RMSE (`-1.87%`).

## 2. Patient-Cluster Bootstrap 95% Confidence Intervals (`1,000` Resamples, `17` Patients)

Resampling treats patients (not overlapping windows) as independent clusters (`seed = 42`):

| Model / Paired Comparison | 30m MAE [95% CI] | 30m RMSE [95% CI] | 60m MAE [95% CI] | 60m RMSE [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **Persistence** | [9.133, 12.687] | [13.941, 18.712] | [15.369, 21.578] | [23.280, 31.389] |
| **Chronos-2 Zero-Shot** | [8.709, 11.864] | [13.229, 17.843] | [15.021, 20.953] | [22.876, 31.180] |
| **Chronos-2 LoRA** | [8.517, 11.620] | [12.964, 17.553] | [14.815, 20.677] | [22.677, 30.958] |
| **Delta (`LoRA - Zero-Shot`)** | **-0.204 [-0.260, -0.147]** | **-0.269 [-0.328, -0.215]** | **-0.224 [-0.308, -0.138]** | **-0.230 [-0.332, -0.125]** |

Every paired delta 95% confidence interval (`LoRA - Zero-Shot`) is strictly negative, indicating consistent patient-level improvement from LoRA adaptation across the `17` held-out test patients.

## 3. Subgroup Comparison (`T1DM` vs. `T2DM`)

> [!WARNING]
> **T1DM Generalization Limit:** The T1DM test subgroup contains **only 2 patients** (`T1_62270509` with `662` windows, `T1_c6a17958` with `2,162` windows; `2,824` total windows), compared with `15` T2DM patients (`14,073` windows). Statistical generalization for T1DM is therefore strictly limited.

| Cohort | Horizon | Model | MAE | RMSE | Mean Bias | R² |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **T1DM (`n = 2`, `2,824`)** | **30m** | Persistence | 10.521 | 15.211 | +0.209 | 0.9321 |
| **T1DM (`n = 2`, `2,824`)** | **30m** | Chronos-2 Zero-Shot | 10.052 | 14.730 | -0.362 | 0.9363 |
| **T1DM (`n = 2`, `2,824`)** | **30m** | **Chronos-2 LoRA** | **9.791** | **14.443** | -0.295 | **0.9388** |
| **T1DM (`n = 2`, `2,824`)** | **60m** | Persistence | 18.187 | **25.509** | +0.422 | **0.8079** |
| **T1DM (`n = 2`, `2,824`)** | **60m** | Chronos-2 Zero-Shot | 18.405 | 26.493 | -1.054 | 0.7928 |
| **T1DM (`n = 2`, `2,824`)** | **60m** | **Chronos-2 LoRA** | **18.111** | 26.159 | -1.030 | 0.7980 |
| **T2DM (`n = 15`, `14,073`)** | **30m** | Persistence | 10.757 | 16.358 | +0.062 | 0.9229 |
| **T2DM (`n = 15`, `14,073`)** | **30m** | Chronos-2 Zero-Shot | 10.103 | 15.436 | -0.171 | 0.9313 |
| **T2DM (`n = 15`, `14,073`)** | **30m** | **Chronos-2 LoRA** | **9.909** | **15.172** | -0.198 | **0.9336** |
| **T2DM (`n = 15`, `14,073`)** | **60m** | Persistence | 18.202 | 27.406 | +0.135 | 0.7828 |
| **T2DM (`n = 15`, `14,073`)** | **60m** | Chronos-2 Zero-Shot | 17.563 | 26.885 | -1.096 | 0.7909 |
| **T2DM (`n = 15`, `14,073`)** | **60m** | **Chronos-2 LoRA** | **17.352** | **26.676** | -1.175 | **0.7942** |

## 4. Per-Patient Locked Test Performance (`17` Test Patients, Pseudonymous IDs)

Chronos-2 LoRA achieves lower `30m MAE` than Zero-Shot on **17 of 17** patients and lower `60m MAE` than Zero-Shot on **16 of 17** patients (`T2_60a694c5`: `13.932` vs. `13.859`).

| Patient ID | Cohort | N | Pers. 30m MAE | ZS 30m MAE | LoRA 30m MAE | Pers. 60m MAE | ZS 60m MAE | LoRA 60m MAE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1_62270509` | T1DM | 662 | 12.722 | 11.939 | **11.663** | 21.540 | 21.160 | **20.910** |
| `T1_c6a17958` | T1DM | 2,162 | 9.847 | 9.474 | **9.218** | **17.161** | 17.561 | 17.254 |
| `T2_0896eee8` | T2DM | 373 | 12.841 | 12.316 | **12.011** | **22.097** | 22.723 | 22.333 |
| `T2_0ce3b577` | T2DM | 1,004 | 10.101 | 8.883 | **8.595** | 18.009 | 16.012 | **15.717** |
| `T2_1fa555c4` | T2DM | 1,201 | 13.585 | 12.303 | **12.208** | 23.303 | 21.709 | **21.682** |
| `T2_38fe83a6` | T2DM | 443 | 12.177 | 11.673 | **11.364** | 20.596 | 19.595 | **19.322** |
| `T2_452cd17a` | T2DM | 461 | **8.750** | 8.855 | 8.834 | **12.807** | 13.257 | 13.243 |
| `T2_60a694c5` | T2DM | 1,263 | 9.006 | 8.577 | **8.573** | 14.517 | **13.859** | 13.932 |
| `T2_808a7e0f` | T2DM | 506 | 5.798 | 5.661 | **5.570** | 9.537 | 9.537 | **9.418** |
| `T2_94eb02fa` | T2DM | 732 | 14.749 | 12.427 | **12.074** | 26.929 | 24.158 | **23.696** |
| `T2_955ef601` | T2DM | 1,198 | 6.132 | 6.197 | **6.069** | 10.277 | 10.289 | **10.118** |
| `T2_a9a7c70a` | T2DM | 2,085 | 7.759 | 7.518 | **7.347** | 13.030 | 12.741 | **12.557** |
| `T2_dc552d30` | T2DM | 1,114 | 14.482 | 12.999 | **12.573** | 25.859 | 24.989 | **24.391** |
| `T2_de7d2a74` | T2DM | 228 | 8.266 | 8.168 | **8.081** | **12.742** | 13.264 | 13.083 |
| `T2_e13009c4` | T2DM | 926 | 9.288 | 9.207 | **8.935** | **15.770** | 16.146 | 15.821 |
| `T2_f44edfbe` | T2DM | 1,306 | 9.225 | 8.605 | **8.484** | 15.044 | 13.982 | **13.922** |
| `T2_f750d8a5` | T2DM | 1,233 | 18.993 | 18.356 | **18.085** | 31.226 | 31.441 | **31.130** |

## 5. Glycemic Zone & Prediction Constraint Summary (`33,794` Total Outputs, `float32` Sensor Floor = `39.6 mg/dL`)

- **LoRA Glycemic Zone Performance (MAE / RMSE / Bias):**
  - `30m`: `<70`: `5.717 / 8.370 / +0.757`; `70-180`: `8.388 / 12.454 / -0.010`; `>180`: `17.902 / 24.338 / -1.453` (beats both Persistence and Zero-Shot MAE/RMSE in all 3 zones).
  - `60m`: `<70`: `10.782 / 16.898 / +4.074`; `70-180`: `14.202 / 20.845 / +0.303`; `>180`: `34.109 / 45.166 / -9.367` (also beats Persistence and Zero-Shot MAE/RMSE in all 3 zones).
- **Constraint Diagnostics (`33,794` raw predictions per model, consistent `float32` precision):**
  - **Persistence:** `0` `< 0 mg/dL`, **`0`** strictly `< 39.6 mg/dL` (`0` at 30m, `0` at 60m; range `39.60..419.40 mg/dL`).
  - **Chronos-2 Zero-Shot:** **`6`** `< 0 mg/dL` (`1` at 30m, `5` at 60m), **`190`** strictly `< 39.6 mg/dL` (`79` at 30m, `111` at 60m; range `-22.72..506.24 mg/dL`).
  - **Chronos-2 LoRA:** **`6`** `< 0 mg/dL` (`1` at 30m, `5` at 60m), **`221`** strictly `< 39.6 mg/dL` (`98` at 30m, `123` at 60m; range `-16.60..503.70 mg/dL`).
- **Separate Nonnegative Clamping Check (LoRA):** Clamping the `6` negative values to `0.0` shifts `30m MAE` `9.88964 -> 9.88959` and `60m MAE` `17.47880 -> 17.47648`.

## 6. Visualizations (`reports/phase_4b/visualizations/`)

- [`mae_comparison_3way.png`](visualizations/mae_comparison_3way.png)
- [`rmse_comparison_3way.png`](visualizations/rmse_comparison_3way.png)
- [`actual_vs_predicted_3way.png`](visualizations/actual_vs_predicted_3way.png)
- [`error_distribution_3way.png`](visualizations/error_distribution_3way.png)
- [`representative_trajectories_3way.png`](visualizations/representative_trajectories_3way.png)
- [`per_patient_comparison_3way.png`](visualizations/per_patient_comparison_3way.png)
- [`training_validation_loss.png`](visualizations/training_validation_loss.png)
