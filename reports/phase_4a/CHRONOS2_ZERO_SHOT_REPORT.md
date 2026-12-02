# Phase 4A — Chronos-2 Zero-Shot Forecasting Report

## 1. Model Configuration & Zero-Shot Execution Verification

- **Checkpoint:** `amazon/chronos-2` (`chronos-forecasting==2.3.2`, `torch==2.15.0+cpu`, `transformers==5.25.0`)
- **Wrapper & Runner:** `src/models/chronos2_forecaster.py` (`Chronos2ZeroShotForecaster`) & `scripts/run_chronos2_zero_shot.py`
- **Configuration:** `configs/chronos2.yaml`
- **Execution Mode:** Strict zero-shot inference inside `torch.no_grad()` with `model.eval()` and `cross_learning=False` (each test sequence is forecast independently; zero weight updates, zero LoRA adapters, zero gradient steps).
- **Hardware & Runtime Telemetry:**
  - Device: `cpu` (Windows 10/11 x64, `8` logical CPU cores, `7.90 GB` physical RAM, no NVIDIA GPU detected).
  - Peak process RSS (256-sequence `bs=128` benchmark): `0.826 GB` (`0.362 GB` before load -> `0.817 GB` after loading `170` weights).
  - Full `16,897`-sequence test runtime (`batch_size=128`, `chunk_size=1024`): **`228.25` seconds** (`74.03` sequences/sec).
- **Tensor Shapes & Target Extraction Contract:**
  - Model A array loaded from `test.npz`: `(16897, 16, 1)` `float32`.
  - Converted univariate Chronos-2 input tensor: `(16897, 1, 16)` (`(batch, n_variates=1, history_length=16)`).
  - Requested forecast horizon: `prediction_length=4` nominal 15-minute steps (`+15m, +30m, +45m, +60m`) at `quantile_levels=[0.1, 0.5, 0.9]`.
  - Raw `predict_quantiles` element tensor shape per sequence: `(1, 4, 3)` (quantiles) and `(1, 4)` (point forecast / `0.5` median quantile).
  - Extracted point predictions: exact `0.5` quantile at step index `1` (`+30m`) and step index `3` (`+60m`).
  - Internal scaling: Handled natively inside `Chronos2Pipeline` without external scaler fitting; zero non-finite predictions generated.

## 2. Overall & Cohort Test Metrics (`model_a_full` Test Split, N = 16,897)

Bias is defined as `mean(y_pred - y_true)` in `mg/dL`.

| Scope | Horizon | Samples | MAE (mg/dL) | RMSE (mg/dL) | MSE (mg/dL²) | Bias (mg/dL) | R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | **30m** | 16,897 | 10.094 | 15.320 | 234.717 | -0.203 | 0.9321 |
| **Overall** | **60m** | 16,897 | 17.703 | 26.820 | 719.321 | -1.089 | 0.7912 |
| **T1DM** | **30m** | 2,824 | 10.052 | 14.730 | 216.968 | -0.362 | 0.9363 |
| **T1DM** | **60m** | 2,824 | 18.405 | 26.493 | 701.902 | -1.054 | 0.7928 |
| **T2DM** | **30m** | 14,073 | 10.103 | 15.436 | 238.279 | -0.171 | 0.9313 |
| **T2DM** | **60m** | 14,073 | 17.563 | 26.885 | 722.816 | -1.096 | 0.7909 |

## 3. Stratified Error by True Glycemic Zone

| Horizon | Target Zone (Actual CGM) | Samples | MAE (mg/dL) | RMSE (mg/dL) | Bias (mg/dL) | R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **30m** | `< 70 mg/dL` | 1,099 | 6.120 | 8.854 | +1.180 | 0.1244 |
| **30m** | `70–180 mg/dL` | 12,822 | 8.549 | 12.648 | +0.079 | 0.7924 |
| **30m** | `> 180 mg/dL` | 2,976 | 18.220 | 24.789 | -1.929 | 0.7458 |
| **60m** | `< 70 mg/dL` | 1,099 | 11.298 | 17.488 | +4.624 | -2.4154 |
| **60m** | `70–180 mg/dL` | 12,828 | 14.366 | 20.987 | +0.441 | 0.4285 |
| **60m** | `> 180 mg/dL` | 2,970 | 34.489 | 45.572 | -9.812 | 0.1372 |

## 4. Per-Patient Breakdown (Pseudonymous IDs, All 17 Test Patients)

| Patient ID | Cohort | Samples | 30m MAE | 30m RMSE | 30m Bias | 30m R² | 60m MAE | 60m RMSE | 60m Bias | 60m R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1_62270509` | T1DM | 662 | 11.939 | 18.655 | -0.675 | 0.8821 | 21.160 | 33.133 | -2.243 | 0.6223 |
| `T1_c6a17958` | T1DM | 2,162 | 9.474 | 13.298 | -0.266 | 0.9407 | 17.561 | 24.097 | -0.689 | 0.8054 |
| `T2_0896eee8` | T2DM | 373 | 12.316 | 17.395 | -0.314 | 0.8783 | 22.723 | 31.342 | -1.826 | 0.6080 |
| `T2_0ce3b577` | T2DM | 1,004 | 8.883 | 14.444 | -0.188 | 0.7800 | 16.012 | 24.629 | -1.358 | 0.3505 |
| `T2_1fa555c4` | T2DM | 1,201 | 12.303 | 18.334 | +0.233 | 0.7385 | 21.709 | 31.801 | -1.440 | 0.2192 |
| `T2_38fe83a6` | T2DM | 443 | 11.673 | 19.033 | -0.461 | 0.8034 | 19.595 | 32.129 | -2.345 | 0.4429 |
| `T2_452cd17a` | T2DM | 461 | 8.855 | 12.019 | +0.097 | 0.8194 | 13.257 | 17.852 | -0.255 | 0.6026 |
| `T2_60a694c5` | T2DM | 1,263 | 8.577 | 13.083 | +0.166 | 0.6572 | 13.859 | 20.710 | -0.350 | 0.1458 |
| `T2_808a7e0f` | T2DM | 506 | 5.661 | 9.393 | -0.064 | 0.7586 | 9.537 | 16.478 | -0.792 | 0.2595 |
| `T2_94eb02fa` | T2DM | 732 | 12.427 | 17.527 | -0.770 | 0.9142 | 24.158 | 34.548 | -2.703 | 0.6652 |
| `T2_955ef601` | T2DM | 1,198 | 6.197 | 9.340 | -0.058 | 0.7865 | 10.289 | 15.248 | -0.951 | 0.4316 |
| `T2_a9a7c70a` | T2DM | 2,085 | 7.518 | 11.524 | -0.590 | 0.8846 | 12.741 | 19.753 | -1.828 | 0.6572 |
| `T2_dc552d30` | T2DM | 1,114 | 12.999 | 18.683 | -0.394 | 0.9385 | 24.989 | 35.278 | -1.186 | 0.7792 |
| `T2_de7d2a74` | T2DM | 228 | 8.168 | 10.666 | +0.647 | 0.8152 | 13.264 | 17.913 | +1.179 | 0.4790 |
| `T2_e13009c4` | T2DM | 926 | 9.207 | 12.791 | +0.865 | 0.8833 | 16.146 | 22.878 | +1.403 | 0.6188 |
| `T2_f44edfbe` | T2DM | 1,306 | 8.605 | 12.492 | -0.293 | 0.8207 | 13.982 | 20.603 | -0.884 | 0.5079 |
| `T2_f750d8a5` | T2DM | 1,233 | 18.356 | 24.877 | -0.540 | 0.8796 | 31.441 | 42.571 | -1.472 | 0.6454 |

## 5. Key Zero-Shot Observations

1. **Out-of-the-box extrapolation advantage at 30 minutes:** Zero-shot Chronos-2 reduces 30-minute MAE from `10.718` to `10.094 mg/dL` and RMSE from `16.172` to `15.320 mg/dL` across `16,897` windows, capturing short-term glucose velocity/curvature purely from the 4-hour univariate CGM window.
2. **Slight negative median drift at 60 minutes:** Using the `0.5` median quantile introduces a `-1.089 mg/dL` bias at +60 minutes (`-1.054` in T1DM, `-1.096` in T2DM), slightly dampening upper hyperglycemia trajectories (`>180 mg/dL` bias `-9.812 mg/dL`).
3. **Zero-shot limits in T1DM 60-minute horizon:** While T1DM 30m RMSE improves (`14.730` vs `15.211`), 60m RMSE is slightly worse than Persistence (`26.493` vs `25.509`), demonstrating why domain adaptation (Phase 4B fine-tuning) and exogenous covariates (meals/insulin in Model B later) matter.
