# Phase 4B — Unresolved Issues, Limitations & Risks

1. **T1DM Test & Validation Subgroup Size (`n = 2` Patients Each):**
   - Only `2` T1DM patients (`T1_62270509`, `T1_c6a17958`; `2,824` windows) exist in the locked test split (`2` in validation as well), vs. `15` T2DM patients (`14,073` test windows).
   - While Chronos-2 LoRA improves T1DM `30m MAE` (`9.791` vs. Zero-Shot `10.052`, Persistence `10.521`) and `60m MAE` (`18.111` vs. Zero-Shot `18.405`, Persistence `18.187`), Persistence still retains lower T1DM `60m RMSE` (`25.509` vs. `26.159`). T1DM generalization evidence remains limited.

2. **Persistent Negative 60-Minute Bias & Unconstrained Output Bounds:**
   - Chronos-2 LoRA exhibits a `-1.151 mg/dL` mean bias at `+60m` (`-9.367 mg/dL` in `>180 mg/dL` windows), similar to Zero-Shot (`-1.089 mg/dL`).
   - Out of `33,794` raw predictions (`16,897 × 2`), Chronos-2 LoRA outputs `6` negative values (`min = -16.60 mg/dL`) and `221` predictions strictly below `39.6 mg/dL` (`float32`), while peaking at `503.70 mg/dL`. Any downstream deployment/prototype API would need explicit range validation or post-processing checks.

3. **Univariate Model A Limitation & Lookback Fixed at 16 Steps:**
   - Strict Model A excludes meals, carbohydrates, insulin, and oral medications. Primary benchmarks stay locked at `16`-step (`240m`) context; longer `64`-step (`16h`) LoRA fine-tuning was deferred out of Phase 4B scope.

4. **Chronos-2 Segment-Level Uniform Sampling in `TRAIN` Mode:**
   - `Chronos2Dataset` (`DatasetMode.TRAIN`) samples each of the `92` continuous training series with equal probability regardless of length (`52` to `1,339` steps).

5. **Validation Baselines Not Computed Separately & Upstream Dataset Version Note:**
   - `--eval-validation` computed full `18,077`-window metrics for `Chronos-2 LoRA` (`30m MAE = 11.624`, `60m MAE = 20.659`), without Persistence/Zero-Shot validation baselines.
   - Per [`DATASETS.md`](../../DATASETS.md), the upstream dataset matches Zhao et al. (2023) / Figshare `10.6084/m9.figshare.21600933` (`CC BY 4.0`), though the exact original Figshare download version (`v1`–`v5`) remains unverified.

6. **Research Prototype Caveat:**
   - All results measure historical CGM regression accuracy only and do not establish clinical safety, validity, or deployment readiness.
