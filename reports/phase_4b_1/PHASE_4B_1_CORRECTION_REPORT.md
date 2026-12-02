# Phase 4B.1 — Colab Notebook Corrections Report

## 1. Scope & Motivation

This correction phase addresses issues identified in the initial Phase 4B commit (`5a0178b`) inside [`notebooks/phase_4b_chronos2_lora_colab.ipynb`](../../notebooks/phase_4b_chronos2_lora_colab.ipynb) and [`configs/chronos2_lora.yaml`](../../configs/chronos2_lora.yaml), without altering Phase 4A artifacts, locked test anchors, patient-disjoint partitions, Model A strict CGM-only inputs, `amazon/chronos-2`, LoRA hyperparameters, `500` training steps, GPU requirement, or unclipped primary evaluation rules.

## 2. Issues Identified & Corrected

### 2.1 Dependency Installation & Escape Corruption
- **Prior issue:**
  1. Unquoted version specifiers (`!pip install -q chronos-forecasting>=2.3.2 ...`) caused shell output redirection in bash/Colab cells instead of passing PEP 440 version constraints to `pip`.
  2. Escape characters (`\t`, `\v`, `\f`, `\a`) corrupted markdown strings when the `.ipynb` JSON was first generated via an inline shell command.
- **Correction:**
  - Replaced `!pip install` with double-quoted, pinned versions matching our verified local environment while preserving Colab's preinstalled CUDA-enabled PyTorch (`torch>=2.2,<3.0`):
    ```bash
    !pip install -q --upgrade-strategy only-if-needed "chronos-forecasting==2.3.2" "peft==0.22.0" "transformers==5.25.0" "accelerate==1.16.0" "huggingface-hub==2.5.0" "safetensors==0.8.0" "einops==0.8.2" "pyyaml==6.0.4"
    ```
  - Added an explicit post-install cell that asserts `torch.cuda.is_available()` and `is_peft_available()`, prints installed versions for `python`, `torch` (plus `torch.version.cuda`), `chronos-forecasting`, `peft`, `transformers`, `accelerate`, `safetensors`, `numpy`, `pandas`, and `pyyaml`, and verifies `Chronos2Pipeline`, `Chronos2Dataset`, `DatasetMode`, `LoraConfig`, and `PeftModel` imports.
  - Regenerated the notebook cleanly using `build_colab_nb.py` and verified all markdown and `17` cells contain zero corrupted escape characters.

### 2.2 Validation Batch-Size Consistency
- **Installed API Verification (`chronos-forecasting==2.3.2`):**
  - Inspection of `Chronos2Pipeline.fit()` (`chronos/chronos2/pipeline.py`, lines 237–245 and 298–305) confirmed that both `train_dataset` (`DatasetMode.TRAIN`) and `eval_dataset` (`DatasetMode.VALIDATION`) are constructed using the same `batch_size` parameter (`8`), whereas setting `per_device_eval_batch_size=64` via `extra_trainer_kwargs` triggered a `Chronos2Trainer` batch-size mismatch warning.
- **Correction:**
  - Updated `notebooks/phase_4b_chronos2_lora_colab.ipynb` to set `BATCH_SIZE = 8` and `per_device_eval_batch_size=BATCH_SIZE` (`8`), aligning training and evaluation batch sizes cleanly.
  - Updated `configs/chronos2_lora.yaml` `training.eval_batch_size` from `64` to `8` to match `src/training/chronos2_finetuning.py` and `Chronos2Pipeline.fit()`.
  - Added a validation batch-shape smoke check (`DatasetMode.VALIDATION`, `batch_size=8`) alongside the training batch-shape smoke check in Cell 9, asserting `context.shape == (8, 16)`, `future_target.shape == (8, 4)`, and `val_ds_check.batch_size == 8`.

### 2.3 Dataset Loading & Integrity Checks in Colab
- **Correction:**
  - Added explicit `LOAD_METHOD = "drive"` (`google.colab.drive.mount("/content/drive")`) and `LOAD_METHOD = "upload"` (`google.colab.files.upload()`) branches in Cell 7.
  - Enforced pre-training checks verifying all required bundle files (`train_series.npz`, `val_windows.npz`, `val_metadata.csv`) exist, zero raw `.xls`/`.xlsx` files are present, every training segment has `ndim == 1`, `len >= 20`, and finite values, `val_windows` has shape `(N, 1, 20)` with finite values, `len(val_meta) == len(val_windows)` with `split == {"val"}` and exact step-2/step-4 target match, and zero train/val patient overlap when `segment_manifest.csv` is present.

## 3. Verification Results

- **Notebook JSON & AST Check:** `17` cells parsed cleanly (`ast.parse` passed on all code cells, zero control-character escape artifacts).
- **Regression Test Added:** [`test_colab_notebook_syntax_pins_and_eval_batch_consistency`](../../tests/unit/test_phase4b_lora.py) verifying quoted pip constraints, `BATCH_SIZE = 8`, `per_device_eval_batch_size=BATCH_SIZE`, `DatasetMode.VALIDATION` smoke check, GPU guard, Drive/upload instructions, and `configs/chronos2_lora.yaml` consistency.
- **GPU Guardrail Check:** `.\.venv\Scripts\python.exe scripts\run_chronos2_lora.py --local-files-only` exited with `2` (`[HALTED] No NVIDIA CUDA GPU detected...`).
- **5-Step CPU Smoke Check:** `.\.venv\Scripts\python.exe scripts\run_chronos2_lora.py --smoke-test --local-files-only --max-val-windows 64` exited `0` in `9.08s` (`trainable=1,206,912/120,684,576 (1.0001%)`, zero batch-size mismatch warnings, zero HF offline retry spam).
- **Full Pytest Suite:** `.\.venv\Scripts\python.exe -m pytest tests/ -v` — **`38 passed, 1 warning in 102.06s`** (Phases 2, 2.1, 3, 3.1, 4A, 4B, and 4B.1).
- **Full GPU Training Status:** **Not run locally (CPU-only machine).** Full `500`-step LoRA fine-tuning remains pending execution of the corrected Colab notebook on an NVIDIA T4+ GPU runtime.
