# Phase 4B — Chronos-2 LoRA Fine-Tuning Summary

> [!NOTE]
> Research Prototype Only: Metrics below summarize offline retrospective forecasting on ShanghaiT1DM / ShanghaiT2DM (`n = 2` T1DM test patients) and do not establish clinical validity or readiness for deployment.

## 1. Execution Status & Provenance

Phase 4B completed `500`-step LoRA fine-tuning of `amazon/chronos-2` on an NVIDIA `Tesla T4` GPU (`Google Colab`), verified the downloaded adapter checkpoint via SHA-256 against `checkpoint-500`, and evaluated raw, unclipped forecasts on the identical Phase 4A locked test partition (`N = 16,897` windows, `17` unseen test patients).

- **Checkpoint & Hardware:** `amazon/chronos-2` (`finetune_mode="lora"`, `r=8`, `lora_alpha=16`, `lora_dropout=0.05`) trained on `Tesla T4` (`torch==2.14.1+cu130`, `chronos==2.3.2`, `peft==0.22.0`, `transformers==5.25.0`, `accelerate==1.16.0`) for `757.36s` (`train_runtime=747.02s`).
- **LoRA Parameter Activation:** `1,206,912` trainable / `120,684,576` total parameters (`1.0001%`), `4,854,584`-byte `adapter_model.safetensors`.
- **Validation Selection (`N = 18,077` validation windows across `17` validation patients):** `checkpoint-500` achieved lowest `eval_loss = 1.81367` (`30m MAE = 11.624`, `RMSE = 17.432`, `R² = 0.8952`; `60m MAE = 20.659`, `RMSE = 30.902`, `R² = 0.6707`). Test data was never touched during training or checkpoint selection.
- **SHA-256 Adapter Integrity:** Active local `models/phase_4b/chronos2_lora/adapter_model.safetensors` is byte-identical (`SHA-256` match `True`) to `phase4b_chronos2_lora_adapter/checkpoint-500/adapter_model.safetensors`.

## 2. Locked Test Results (`N = 16,897` Identical Test Anchors)

| Horizon | Model | MAE (mg/dL) | RMSE (mg/dL) | Mean Bias (mg/dL) | R² |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **30m** | Persistence Baseline | 10.718 | 16.172 | +0.087 | 0.9244 |
| **30m** | Chronos-2 Zero-Shot | 10.094 | 15.320 | -0.203 | 0.9321 |
| **30m** | **Chronos-2 LoRA (`checkpoint-500`)** | **9.890** | **15.053** | -0.214 | **0.9345** |
| **60m** | Persistence Baseline | 18.199 | 27.098 | +0.183 | 0.7869 |
| **60m** | Chronos-2 Zero-Shot | 17.703 | 26.820 | -1.089 | 0.7912 |
| **60m** | **Chronos-2 LoRA (`checkpoint-500`)** | **17.479** | **26.590** | -1.151 | **0.7948** |

- **1,000-Resample Patient-Cluster Bootstrap (`LoRA - Zero-Shot`):**
  - `30m`: `delta MAE = -0.204` (`95% CI [-0.260, -0.147]`), `delta RMSE = -0.269` (`95% CI [-0.328, -0.215]`).
  - `60m`: `delta MAE = -0.224` (`95% CI [-0.308, -0.138]`), `delta RMSE = -0.230` (`95% CI [-0.332, -0.125]`).
- **T1DM Limitation:** T1DM locked-test generalization rests on **only `n = 2` patients** (`2,824` windows vs. `14,073` across `15` T2DM patients).
- **Constraint Diagnostics (`33,794` raw predictions, `float32`-consistent sensor floor):** Persistence `0` `< 0` / `0` `< 39.6`; Zero-Shot `6` `< 0` / `190` `< 39.6`; LoRA `6` `< 0` / `221` `< 39.6`.

## 3. Deliverables & Visualization Suite

- **Audit & Phase 4B Reports:** [`PHASE_4B_AUDIT.md`](PHASE_4B_AUDIT.md), [`FINETUNING_DATA_REPORT.md`](FINETUNING_DATA_REPORT.md), [`LORA_CONFIGURATION_REPORT.md`](LORA_CONFIGURATION_REPORT.md), [`TRAINING_REPORT.md`](TRAINING_REPORT.md), [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md), [`FINAL_TEST_COMPARISON.md`](FINAL_TEST_COMPARISON.md), [`UNRESOLVED_ISSUES.md`](UNRESOLVED_ISSUES.md), plus [`PHASE_4B_1_CORRECTION_REPORT.md`](../phase_4b_1/PHASE_4B_1_CORRECTION_REPORT.md) and [`PHASE_4B_2_CORRECTION_REPORT.md`](../phase_4b_2/PHASE_4B_2_CORRECTION_REPORT.md).
- **All 7 Visualizations (`reports/phase_4b/visualizations/`):** `mae_comparison_3way.png`, `rmse_comparison_3way.png`, `actual_vs_predicted_3way.png`, `error_distribution_3way.png`, `representative_trajectories_3way.png`, `per_patient_comparison_3way.png`, and `training_validation_loss.png`.
