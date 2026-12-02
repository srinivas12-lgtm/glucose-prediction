# Phase 4A — Persistence Baseline Report

## 1. Model Definition & Compliance

- **Implementation:** `src/models/persistence.py` (`PersistenceBaseline`)
- **Runner:** `scripts/run_persistence.py`
- **Formulation:** Naive last-observation-carried-forward baseline predicting $\hat{y}(t + 30\text{m}) = \hat{y}(t + 60\text{m}) = \text{CGM}(t)$, where $\text{CGM}(t) = X[:, -1, 0]$ is the glucose value at the anchor timestamp ($t = 0$).
- **Model A Policy Compliance:** Uses strictly the univariate CGM lookback tensor `(16897, 16, 1)` with zero exogenous features and zero training.
- **Test Execution Runtime:** `0.00047` seconds wall-clock on CPU across `16,897` test windows.

## 2. Overall & Cohort Test Metrics (`model_a_full` Test Split, N = 16,897)

Bias is defined as `mean(y_pred - y_true)` in `mg/dL` (positive = overprediction, negative = underprediction).

| Scope | Horizon | Samples | MAE (mg/dL) | RMSE (mg/dL) | MSE (mg/dL²) | Bias (mg/dL) | R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | **30m** | 16,897 | 10.718 | 16.172 | 261.534 | +0.087 | 0.9244 |
| **Overall** | **60m** | 16,897 | 18.199 | 27.098 | 734.298 | +0.183 | 0.7869 |
| **T1DM** | **30m** | 2,824 | 10.521 | 15.211 | 231.375 | +0.209 | 0.9321 |
| **T1DM** | **60m** | 2,824 | 18.187 | 25.509 | 650.694 | +0.422 | 0.8079 |
| **T2DM** | **30m** | 14,073 | 10.757 | 16.358 | 267.586 | +0.062 | 0.9229 |
| **T2DM** | **60m** | 14,073 | 18.202 | 27.406 | 751.075 | +0.135 | 0.7828 |

## 3. Stratified Error by True Glycemic Zone

| Horizon | Target Zone (Actual CGM) | Samples | MAE (mg/dL) | RMSE (mg/dL) | Bias (mg/dL) | R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **30m** | `< 70 mg/dL` | 1,099 | 6.263 | 9.449 | +2.987 | 0.0027 |
| **30m** | `70–180 mg/dL` | 12,822 | 8.965 | 13.324 | +0.683 | 0.7696 |
| **30m** | `> 180 mg/dL` | 2,976 | 19.916 | 26.213 | -3.553 | 0.7157 |
| **60m** | `< 70 mg/dL` | 1,099 | 12.023 | 18.469 | +7.834 | -2.8095 |
| **60m** | `70–180 mg/dL` | 12,828 | 14.811 | 21.548 | +1.877 | 0.3975 |
| **60m** | `> 180 mg/dL` | 2,970 | 35.121 | 45.232 | -9.965 | 0.1500 |

Notice the characteristic regression-to-the-mean bias of Persistence: when future glucose falls below `70 mg/dL`, anchor glucose tended to be higher (`+7.83 mg/dL` positive bias at 60m), whereas when future glucose exceeds `180 mg/dL`, anchor glucose tended to be lower (`-9.97 mg/dL` negative bias at 60m).

## 4. Per-Patient Breakdown (Pseudonymous IDs, All 17 Test Patients >= 228 Samples)

| Patient ID | Cohort | Samples | 30m MAE | 30m RMSE | 30m R² | 60m MAE | 60m RMSE | 60m R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1_62270509` | T1DM | 662 | 12.722 | 19.423 | 0.8721 | 21.540 | 32.229 | 0.6427 |
| `T1_c6a17958` | T1DM | 2,162 | 9.847 | 13.664 | 0.9374 | 17.161 | 23.062 | 0.8217 |
| `T2_0896eee8` | T2DM | 373 | 12.841 | 18.236 | 0.8663 | 22.097 | 30.611 | 0.6261 |
| `T2_0ce3b577` | T2DM | 1,004 | 10.101 | 16.155 | 0.7248 | 18.009 | 26.936 | 0.2231 |
| `T2_1fa555c4` | T2DM | 1,201 | 13.585 | 19.740 | 0.6968 | 23.303 | 32.951 | 0.1618 |
| `T2_38fe83a6` | T2DM | 443 | 12.177 | 19.243 | 0.7991 | 20.596 | 32.816 | 0.4188 |
| `T2_452cd17a` | T2DM | 461 | 8.750 | 11.811 | 0.8257 | 12.807 | 17.316 | 0.6261 |
| `T2_60a694c5` | T2DM | 1,263 | 9.006 | 13.719 | 0.6231 | 14.517 | 22.010 | 0.0352 |
| `T2_808a7e0f` | T2DM | 506 | 5.798 | 10.063 | 0.7229 | 9.537 | 17.199 | 0.1933 |
| `T2_94eb02fa` | T2DM | 732 | 14.749 | 20.312 | 0.8848 | 26.929 | 36.709 | 0.6220 |
| `T2_955ef601` | T2DM | 1,198 | 6.132 | 9.355 | 0.7858 | 10.277 | 15.385 | 0.4213 |
| `T2_a9a7c70a` | T2DM | 2,085 | 7.759 | 12.144 | 0.8718 | 13.030 | 20.421 | 0.6336 |
| `T2_dc552d30` | T2DM | 1,114 | 14.482 | 20.086 | 0.9290 | 25.859 | 35.224 | 0.7799 |
| `T2_de7d2a74` | T2DM | 228 | 8.266 | 10.687 | 0.8145 | 12.742 | 17.465 | 0.5047 |
| `T2_e13009c4` | T2DM | 926 | 9.288 | 13.208 | 0.8756 | 15.770 | 22.306 | 0.6376 |
| `T2_f44edfbe` | T2DM | 1,306 | 9.225 | 13.670 | 0.7853 | 15.044 | 22.179 | 0.4297 |
| `T2_f750d8a5` | T2DM | 1,233 | 18.993 | 25.456 | 0.8739 | 31.226 | 41.434 | 0.6641 |

Large glycemic variability across patients is evident even in the naive baseline: `T2_808a7e0f` (`30m MAE = 5.80`) vs. `T2_f750d8a5` (`30m MAE = 18.99`, `60m MAE = 31.23`).
