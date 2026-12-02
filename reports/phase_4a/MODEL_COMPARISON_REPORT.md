# Phase 4A — Model Comparison Report (Persistence vs. Chronos-2 Zero-Shot)

## 1. Primary 16-Step (`240 min`) Test Comparison (`N = 16,897` Identical Anchors)

All primary comparisons evaluate `PersistenceBaseline` and `amazon/chronos-2` (`0.5` median quantile, zero-shot, `cross_learning=False`) on the exact same `16,897` test sequences across `17` unseen patients (`2` T1DM, `15` T2DM).

### 1.1 Overall Performance

| Horizon | Metric | Persistence | Chronos-2 Zero-Shot | Delta (Chronos-2 - Pers.) | Relative Improvement | Chronos-2 Win Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **30m** | **MAE (mg/dL)** | 10.718 | **10.094** | -0.624 | **+5.82%** | 51.70% (tie 0.13%) |
| **30m** | **RMSE (mg/dL)** | 16.172 | **15.320** | -0.852 | **+5.27%** | — |
| **30m** | **MSE (mg/dL²)** | 261.534 | **234.717** | -26.817 | +10.25% | — |
| **30m** | **Bias (mg/dL)** | +0.087 | -0.203 | — | — | — |
| **30m** | **R²** | 0.9244 | **0.9321** | +0.0078 | — | — |
| **60m** | **MAE (mg/dL)** | 18.199 | **17.703** | -0.496 | **+2.73%** | 50.16% (tie 0.13%) |
| **60m** | **RMSE (mg/dL)** | 27.098 | **26.820** | -0.278 | **+1.03%** | — |
| **60m** | **MSE (mg/dL²)** | 734.298 | **719.321** | -14.977 | +2.04% | — |
| **60m** | **Bias (mg/dL)** | +0.183 | -1.089 | — | — | — |
| **60m** | **R²** | 0.7869 | **0.7912** | +0.0043 | — | — |

### 1.2 Cohort Comparison (T1DM vs. T2DM)

| Cohort | Horizon | Samples | Pers. MAE | Chronos-2 MAE | MAE Impr. | Pers. RMSE | Chronos-2 RMSE | RMSE Impr. | Pers. R² | Chronos-2 R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **T1DM** | **30m** | 2,824 | 10.521 | **10.052** | **+4.46%** | 15.211 | **14.730** | **+3.16%** | 0.9321 | **0.9363** |
| **T1DM** | **60m** | 2,824 | **18.187** | 18.405 | -1.19% | **25.509** | 26.493 | -3.86% | **0.8079** | 0.7928 |
| **T2DM** | **30m** | 14,073 | 10.757 | **10.103** | **+6.09%** | 16.358 | **15.436** | **+5.63%** | 0.9229 | **0.9313** |
| **T2DM** | **60m** | 14,073 | 18.202 | **17.563** | **+3.51%** | 27.406 | **26.885** | **+1.90%** | 0.7828 | **0.7909** |

### 1.3 Glycemic Zone Comparison

| Horizon | Target Zone | Samples | Pers. MAE | Chronos-2 MAE | Pers. RMSE | Chronos-2 RMSE | Pers. Bias | Chronos-2 Bias |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **30m** | `< 70 mg/dL` | 1,099 | 6.263 | **6.120** | 9.449 | **8.854** | +2.987 | **+1.180** |
| **30m** | `70–180 mg/dL` | 12,822 | 8.965 | **8.549** | 13.324 | **12.648** | +0.683 | **+0.079** |
| **30m** | `> 180 mg/dL` | 2,976 | 19.916 | **18.220** | 26.213 | **24.789** | -3.553 | **-1.929** |
| **60m** | `< 70 mg/dL` | 1,099 | 12.023 | **11.298** | 18.469 | **17.488** | +7.834 | **+4.624** |
| **60m** | `70–180 mg/dL` | 12,828 | 14.811 | **14.366** | 21.548 | **20.987** | +1.877 | **+0.441** |
| **60m** | `> 180 mg/dL` | 2,970 | 35.121 | **34.489** | **45.232** | 45.572 | -9.965 | -9.812 |

### 1.4 Per-Patient Comparison Summary (`17` Unseen Test Patients)

- **30-minute MAE:** Chronos-2 improves over Persistence on **15 of 17** test patients (up to `+15.75%` on `T2_94eb02fa`, `+12.06%` on `T2_0ce3b577`, and `+10.24%` on `T2_dc552d30`), with minor regressions (`~1.1%`) on two low-variance patients (`T2_452cd17a`, `T2_955ef601`).
- **60-minute MAE:** Chronos-2 improves over Persistence on **10 of 17** test patients (up to `+11.09%` on `T2_0ce3b577` and `+10.29%` on `T2_94eb02fa`), while high-volatility patients without exogenous meal/insulin cues (`T1_c6a17958`, `T2_0896eee8`, `T2_f750d8a5`) show flat or negative deltas at the 60m horizon.

| Patient ID | Cohort | Samples | 30m Pers. MAE | 30m Chronos-2 MAE | 30m Impr. | 60m Pers. MAE | 60m Chronos-2 MAE | 60m Impr. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T1_62270509` | T1DM | 662 | 12.722 | **11.939** | +6.15% | 21.540 | **21.160** | +1.76% |
| `T1_c6a17958` | T1DM | 2,162 | 9.847 | **9.474** | +3.79% | **17.161** | 17.561 | -2.33% |
| `T2_0896eee8` | T2DM | 373 | 12.841 | **12.316** | +4.09% | **22.097** | 22.723 | -2.83% |
| `T2_0ce3b577` | T2DM | 1,004 | 10.101 | **8.883** | +12.06% | 18.009 | **16.012** | +11.09% |
| `T2_1fa555c4` | T2DM | 1,201 | 13.585 | **12.303** | +9.44% | 23.303 | **21.709** | +6.84% |
| `T2_38fe83a6` | T2DM | 443 | 12.177 | **11.673** | +4.14% | 20.596 | **19.595** | +4.86% |
| `T2_452cd17a` | T2DM | 461 | **8.750** | 8.855 | -1.19% | **12.807** | 13.257 | -3.52% |
| `T2_60a694c5` | T2DM | 1,263 | 9.006 | **8.577** | +4.76% | 14.517 | **13.859** | +4.53% |
| `T2_808a7e0f` | T2DM | 506 | 5.798 | **5.661** | +2.37% | 9.537 | **9.537** | +0.00% |
| `T2_94eb02fa` | T2DM | 732 | 14.749 | **12.427** | +15.75% | 26.929 | **24.158** | +10.29% |
| `T2_955ef601` | T2DM | 1,198 | **6.132** | 6.197 | -1.07% | **10.277** | 10.289 | -0.11% |
| `T2_a9a7c70a` | T2DM | 2,085 | 7.759 | **7.518** | +3.11% | 13.030 | **12.741** | +2.22% |
| `T2_dc552d30` | T2DM | 1,114 | 14.482 | **12.999** | +10.24% | 25.859 | **24.989** | +3.37% |
| `T2_de7d2a74` | T2DM | 228 | 8.266 | **8.168** | +1.19% | **12.742** | 13.264 | -4.10% |
| `T2_e13009c4` | T2DM | 926 | 9.288 | **9.207** | +0.86% | **15.770** | 16.146 | -2.38% |
| `T2_f44edfbe` | T2DM | 1,306 | 9.225 | **8.605** | +6.72% | 15.044 | **13.982** | +7.06% |
| `T2_f750d8a5` | T2DM | 1,233 | 18.993 | **18.356** | +3.35% | **31.226** | 31.441 | -0.69% |

## 2. Secondary Context-Length Sensitivity Experiment (`16` vs. `32` vs. `64` Steps)

Kept strictly separate from the canonical `16`-step benchmark above. Longer lookback windows retain slightly fewer contiguous-segment test anchors (`16,897 -> 16,497 -> 15,742`), so each row compares Persistence and Chronos-2 on that lookback window's own identical test anchors across all `17` test patients:

| Lookback | Window | Test Samples | Pers. 30m MAE | Chronos-2 30m MAE | Pers. 60m MAE | Chronos-2 60m MAE | Chronos-2 Runtime |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **16 steps** | 240m (4h) | 16,897 | 10.718 | 10.094 | 18.199 | 17.703 | 228.25s |
| **32 steps** | 480m (8h) | 16,497 | 10.632 | 10.408 | **18.081** | 18.838 | 282.07s |
| **64 steps** | 960m (16h) | 15,742 | 10.657 | **9.737** | 18.180 | **17.458** | 339.08s |

- **Key Finding:** Increasing context from `16` steps (`4h`) to `64` steps (`16h`) cuts Chronos-2 30m MAE to **`9.737 mg/dL`** (`+8.64%` over Persistence `10.657`), reduces 30m RMSE from `16.133` to **`14.585 mg/dL`**, and turns T1DM 60m performance from a regression (`18.405` vs `18.187` at `L=16`) into a clear gain (**`16.877`** vs `18.101`, `RMSE 24.061` vs `25.328`, `N=2,598`).
- **Non-monotonic `L=32` behavior:** At `32` steps (`8h`), Chronos-2 underperforms `16` steps overall (`60m MAE 18.838` vs `17.703`), motivating explicit context-length ablations (`16` vs `64`) during Phase 4B fine-tuning.

## 3. Visualizations

All privacy-safe visual comparisons (using pseudonymous IDs only) are saved under `reports/phase_4a/visualizations/`:
- `actual_vs_predicted.png`
- `error_distribution.png`
- `model_comparison_bars.png`
- `representative_trajectories.png`
- `context_length_comparison.png`
