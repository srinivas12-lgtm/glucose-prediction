# Phase 4B — Training Report

## 1. Hardware Guardrail & Execution Strategy

- **Local Workstation:** Windows 10/11 x64, `8` logical CPU cores, `7.90 GB` RAM, no NVIDIA CUDA GPU.
- **Full Training Guardrail:** Running `scripts/run_chronos2_lora.py --local-files-only` without CUDA halted immediately with exit code `2`:
  > `[HALTED] No NVIDIA CUDA GPU detected. Per Phase 4B compute guardrails, full Chronos-2 LoRA fine-tuning (num_steps=500) must run on a GPU runtime (e.g., Google Colab T4/L4/A100 using notebooks/phase_4b_chronos2_lora_colab.ipynb). Pass --smoke-test for a tiny local CPU verification run.`

## 2. Primary GPU Training Configuration (`configs/chronos2_lora.yaml` & Colab Notebook)

- `model_id`: `amazon/chronos-2`
- `finetune_mode`: `lora` (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`)
- `context_length`: `16` (`min_past=16`)
- `prediction_length`: `4`
- `learning_rate`: `1e-5` (`lr_scheduler_type="linear"`)
- `num_steps`: `500`
- `batch_size`: `8`
- `eval_steps` / `save_steps`: `100` (`load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`)
- `seed`: `42`
- **Target checkpoint path:** `models/phase_4b/chronos2_lora`

## 3. Local 5-Step CPU Pipeline Smoke Test Results

Executed locally on real de-identified Shanghai training series (`92` continuous series) and `128` validation windows to verify end-to-end training mechanics (`--smoke-test --local-files-only --max-val-windows 128`):

| Step | Train Loss | Grad Norm | Learning Rate | Eval Loss (`N=128`) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8151 | 1.868 | 1.0e-5 | — |
| 2 | 1.1378 | 4.063 | 8.0e-6 | — |
| 3 | 0.8907 | 2.661 | 6.0e-6 | — |
| 4 | 1.2904 | 4.293 | 4.0e-6 | — |
| 5 | 2.2248 | 2.823 | 2.0e-6 | **1.5914** |

- **Smoke Test Runtime:** `16.67s` (`11.62s` trainer execution + checkpoint save + reload inference check on CPU).
- **Important Caveat:** The `5`-step CPU run is purely a software/pipeline smoke test (`batch_size=4`, `5` steps) and is **not** a converged fine-tuned model.

## 4. Full GPU Fine-Tuning Run (Colab Instructions)

1. Confirm dataset usage terms (`DATASETS.md`) and upload **only** the gitignored de-identified files under `data/processed/phase_4b/` (`train_series.npz`, `val_windows.npz`, `val_metadata.csv`) to your private Google Drive or Colab runtime.
2. Open [`notebooks/phase_4b_chronos2_lora_colab.ipynb`](../../notebooks/phase_4b_chronos2_lora_colab.ipynb) on Google Colab with **T4 GPU (or better)**.
3. Execute all cells to complete the `500`-step LoRA fine-tuning run, download `phase4b_chronos2_lora_adapter.zip`, extract into `models/phase_4b/` (`chronos2_lora/` + `training_run.json`), and execute:
   ```powershell
   .\.venv\Scripts\python.exe scripts\evaluate_phase4b.py --local-files-only --eval-validation
   ```
