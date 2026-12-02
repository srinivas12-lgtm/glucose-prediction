# Phase 4B — Final Test Comparison (Persistence vs. Zero-Shot vs. Chronos-2 LoRA)

## 1. Evaluation Protocol & Cohort Caveats

- **Locked Test Partition:** Identical to Phase 4A (`data/processed/model_a_full/test.npz`, `16,897` anchors across `17` unseen test patients and `20` sessions).
- **Subgroup Generalization Limitation:** The T1DM test subgroup contains only **2 patients** (`T1_62270509` with `662` windows and `T1_c6a17958` with `2,162` windows; `2,824` T1DM windows total vs. `14,073` T2DM across `15` patients). Consequently, T1DM generalization evidence is statistically limited and must be interpreted alongside patient-cluster confidence intervals.
- **Prediction Extraction:** Exact `0.5` median quantile from a `4`-step forecast (`step 2` / index `1` = `+30m`, `step 4` / index `3` = `+60m`).
- **Bias Sign Convention:** Mean prediction bias = `mean(y_pred - y_true)` (`mg/dL`).
- **Post-Processing Policy:** Primary metrics keep unclipped raw predictions. Any nonnegative `np.maximum(y_pred, 0.0)` check runs strictly separately in `phase4b_evaluator.py`.

## 2. Verified Baseline Metrics (`N = 16,897` Locked Test Anchors) & LoRA Status

| Model | Scope | 30m MAE | 30m RMSE | 30m Bias | 30m R² | 60m MAE | 60m RMSE | 60m Bias | 60m R² |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Persistence Baseline** | Overall | 10.718 | 16.172 | +0.087 | 0.9244 | 18.199 | 27.098 | +0.183 | 0.7869 |
| **Chronos-2 Zero-Shot** | Overall | 10.094 | 15.320 | -0.203 | 0.9321 | 17.703 | 26.820 | -1.089 | 0.7912 |
| **Chronos-2 LoRA (500 steps GPU)** | Overall | *Pending Colab GPU run* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| **Persistence Baseline** | T1DM (`n=2`) | 10.521 | 15.211 | +0.209 | 0.9321 | 18.187 | 25.509 | +0.422 | 0.8079 |
| **Chronos-2 Zero-Shot** | T1DM (`n=2`) | 10.052 | 14.730 | -0.362 | 0.9363 | 18.405 | 26.493 | -1.054 | 0.7928 |
| **Persistence Baseline** | T2DM (`n=15`) | 10.757 | 16.358 | +0.062 | 0.9229 | 18.202 | 27.406 | +0.135 | 0.7828 |
| **Chronos-2 Zero-Shot** | T2DM (`n=15`) | 10.103 | 15.436 | -0.171 | 0.9313 | 17.563 | 26.885 | -1.096 | 0.7909 |

## 3. Verified Zero-Shot Prediction Constraint Diagnostics (`33,794` Values)

- **Chronos-2 Zero-Shot (from Phase 4A raw outputs):**
  - Negative predictions (`< 0 mg/dL`): `6`
  - Below dataset sensor floor (`< 39.6 mg/dL`): `190`
  - Range (`min .. max`): `-22.72 .. 506.24 mg/dL`

## 4. Completing the 3-Way Test Comparison After Colab Training

Once [`notebooks/phase_4b_chronos2_lora_colab.ipynb`](../../notebooks/phase_4b_chronos2_lora_colab.ipynb) completes and the downloaded adapter is extracted into `models/phase_4b/chronos2_lora/`, run:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_phase4b.py --local-files-only --eval-validation
```

This command writes `data/processed/phase_4b/predictions/phase4b_evaluation_summary.json` (containing 3-way metrics, `1,000`-resample patient-cluster 95% bootstrap CIs, constraint audits, and nonnegative post-processing comparison) and all 7 charts in `reports/phase_4b/visualizations/`.
