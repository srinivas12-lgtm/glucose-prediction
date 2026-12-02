# Phase 4B — Validation Report

## 1. Validation Partition & Checkpoint Selection Policy

- **Validation Cohort:** `17` unseen validation patients (`2` T1DM, `15` T2DM; `18` sessions; `18` continuous gap-free segments; `18,077` sliding `20`-step windows: `16` lookback + `4` future steps).
- **Disjointness Check:** `0` patient overlap (`pseudo_patient_id` and base `patient_id`) with either training (`78` patients) or locked test (`17` patients).
- **Checkpoint Selection Policy:** Exclusively `metric_for_best_model = "eval_loss"` evaluated every `100` optimization steps inside `Chronos2Pipeline.fit()`, with `load_best_model_at_end = True`. Test data is never touched during training, checkpoint selection, or hyperparameter adjustment.

## 2. Observed Validation Metrics

- **Local 5-Step CPU Smoke Check (`--smoke-test --max-val-windows 128`):**
  - `eval_loss` at step `5`: `1.5914` (`128` validation windows, `7.332s` eval runtime).
  - Purpose: Software verification only; not evaluated for checkpoint quality.
- **Full `500`-Step Colab GPU Validation Run (`18,077` validation windows):**
  - **Status:** Pending execution of [`notebooks/phase_4b_chronos2_lora_colab.ipynb`](../../notebooks/phase_4b_chronos2_lora_colab.ipynb) on a GPU runtime (NVIDIA T4 or better).
  - Running Cell 7 of the Colab notebook computes validation `30m` and `60m` MAE/RMSE on all `18,077` validation windows directly from the reloaded best LoRA checkpoint, and local post-training execution with `--eval-validation` logs full subgroup validation metrics into `phase4b_evaluation_summary.json`.
