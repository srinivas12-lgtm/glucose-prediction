# Phase 4B — LoRA Configuration & Activation Report

## 1. Starting Checkpoint & Package Versions

- **Pretrained Checkpoint:** `amazon/chronos-2` (`Chronos2Model`)
- **Verified Local Environment Versions:**
  - `Python`: `3.11.0`
  - `torch`: `2.15.0+cpu`
  - `chronos-forecasting`: `2.3.2`
  - `transformers`: `5.25.0`
  - `peft`: `0.22.0`

## 2. LoRA Configuration (`configs/chronos2_lora.yaml`)

- **Method:** `finetune_mode: lora`
- **Rank (`r`):** `8`
- **Alpha (`lora_alpha`):** `16`
- **Dropout (`lora_dropout`):** `0.05`
- **Bias:** `none`
- **Target Modules Verified in `amazon/chronos-2`:**
  - `self_attention.q` (`24` linear layers matched across encoder blocks)
  - `self_attention.k` (`24` linear layers)
  - `self_attention.v` (`24` linear layers)
  - `self_attention.o` (`24` linear layers)
  - `output_patch_embedding.output_layer` (`1` residual/output projection layer)

## 3. Mandatory Safeguards Against Silent Full Fine-Tuning

Inspection of installed `chronos/chronos2/pipeline.py` (lines 181–190) confirmed that `Chronos2Pipeline.fit()` **silently falls back to `finetune_mode="full"`** with a warning if `peft` is unavailable. To guarantee this can never happen:

1. **Pre-fit safeguard (`verify_peft_and_targets`):** Explicitly verifies `import peft` and `transformers.utils.import_utils.is_peft_available() == True`, and asserts every requested target module pattern resolves to `>= 1` module in `amazon/chronos-2` before `fit()` starts; otherwise raises `LoRAActivationError`.
2. **Post-fit safeguard (`verify_trained_lora_pipeline`):** Asserts returned model is an instance of `peft.PeftModel`, verifies `peft_config` is populated, asserts `0 < trainable_params < total_params`, verifies `adapter_config.json` and `adapter_model.safetensors` exist on disk, and reloads the saved adapter checkpoint via `Chronos2Pipeline.from_pretrained` (merging PEFT weights) for an inference check.

## 4. Verified Parameter Counts & Adapter Size (`smoke_training_run.json`)

- **Total Model Parameters:** `120,684,576`
- **Trainable LoRA Parameters:** `1,206,912`
- **Trainable Percentage:** `1.0001%` (`1.000055%`)
- **Saved Adapter Weights (`adapter_model.safetensors`):** `4,854,584` bytes (`~4.63 MB`)
