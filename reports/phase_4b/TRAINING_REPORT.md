# Phase 4B — Training Report

## 1. Local Guardrail vs. Colab GPU Execution Environment

- **Local CPU Guardrail Verified:** Running `scripts/run_chronos2_lora.py --local-files-only` without CUDA halted immediately with exit code `2` (`[HALTED] No NVIDIA CUDA GPU detected`). A `5`-step CPU smoke check (`--smoke-test`) verified the end-to-end LoRA training/reload pipeline in `9.08s`–`16.67s`.
- **Colab GPU Training Runtime (`models/phase_4b/phase4b_chronos2_lora_adapter/training_run.json` & `trainer_state.json`):**
  - GPU: `Tesla T4` (`device = "cuda"`)
  - Packages: `torch==2.14.1+cu130`, `chronos==2.3.2`, `peft==0.22.0`, `transformers==5.25.0`, `accelerate==1.16.0`
  - Elapsed duration: `757.36s` total (`train_runtime = 747.02s`, `5.355` samples/sec, `0.669` steps/sec)

## 2. Fine-Tuning Configuration (`configs/chronos2_lora.yaml`)

- `model_id`: `amazon/chronos-2` (`finetune_mode="lora"`)
- LoRA config: `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `bias="none"`, targeting `self_attention.{q,v,k,o}` (`24` layers each) + `output_patch_embedding.output_layer` (`1` layer)
- Parameter counts: `1,206,912` trainable / `120,684,576` total (`1.0001%`); saved `adapter_model.safetensors` = `4,854,584` bytes
- Training inputs: `92` continuous gap-free univariate CGM series (`78` patients, `87` sessions, `90,606` eligible `(16->4)` windows)
- Validation inputs: `18,077` sliding `20`-step `(16+4)` windows (`17` validation patients, `18` sessions)
- Hyperparameters: `context_length=16`, `min_past=16`, `prediction_length=4`, `learning_rate=1e-5` (linear decay), `num_steps=500`, `batch_size=8`, `per_device_eval_batch_size=8`, `eval_steps=100`, `save_steps=100`, `seed=42`

## 3. Recorded Training & Validation Loss Trajectory

| Step | Epoch | Training Loss | Grad Norm | Learning Rate | Validation `eval_loss` (`N = 18,077`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.1 | 1.8425 | 2.267 | 9.02e-6 | — |
| 100 | 0.2 | 1.7742 | 2.831 | 8.02e-6 | 1.8362 |
| 150 | 0.3 | 1.9143 | 4.210 | 7.02e-6 | — |
| 200 | 0.4 | 1.8096 | 2.844 | 6.02e-6 | 1.8260 |
| 250 | 0.5 | 1.9902 | 2.490 | 5.02e-6 | — |
| 300 | 0.6 | 1.8135 | 2.692 | 4.02e-6 | 1.8188 |
| 350 | 0.7 | 2.0550 | 2.280 | 3.02e-6 | — |
| 400 | 0.8 | 1.9408 | 3.490 | 2.02e-6 | 1.8154 |
| 450 | 0.9 | 1.9699 | 2.543 | 1.02e-6 | — |
| **500** | **1.0** | **1.8078** | **2.408** | **2.00e-8** | **1.8137** *(Best)* |

- **Mean Logged Training Loss:** `1.8918` across `500` steps.
- **Selected Best Checkpoint:** `checkpoint-500` (`best_eval_loss = 1.8136717081069946`), verified byte-identical (`SHA-256` match) to the active `models/phase_4b/chronos2_lora/adapter_model.safetensors`.
- **Loss Curve Visualization:** Saved at [`visualizations/training_validation_loss.png`](visualizations/training_validation_loss.png).
