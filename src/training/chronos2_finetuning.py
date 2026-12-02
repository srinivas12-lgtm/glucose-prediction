"""Chronos-2 LoRA fine-tuning module with strict PEFT verification and GPU safeguards."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class LoRAActivationError(RuntimeError):
    """Raised whenever PEFT or LoRA adapter activation cannot be verified."""


class MissingGPUError(RuntimeError):
    """Raised when full fine-tuning is requested on a CPU-only machine without smoke override."""


@dataclass(frozen=True)
class LoRAFinetuneResult:
    """Verified outcome and telemetry from Chronos-2 LoRA fine-tuning."""

    adapter_dir: Path
    output_dir: Path
    total_params: int
    trainable_params: int
    trainable_pct: float
    target_modules_matched: dict[str, int]
    lora_config_summary: dict[str, Any]
    training_history: list[dict[str, Any]]
    best_model_checkpoint: str | None
    best_eval_loss: float | None
    elapsed_seconds: float
    device: str
    adapter_checkpoint_bytes: int


def verify_peft_and_targets(model: Any, target_modules: list[str]) -> dict[str, int]:
    """Verify `peft` imports cleanly and requested LoRA target modules exist in `model`."""
    try:
        from peft import LoraConfig, PeftModel, get_peft_model  # noqa: F401
    except Exception as exc:
        raise LoRAActivationError(
            "PEFT (`peft`) is required for Chronos-2 LoRA fine-tuning. Full fine-tuning fallback is disabled."
        ) from exc

    from transformers.utils.import_utils import is_peft_available

    if not is_peft_available():
        raise LoRAActivationError("transformers.is_peft_available() returned False; refusing full fine-tuning.")

    module_names = [name for name, _ in model.named_modules()]
    counts: dict[str, int] = {}
    for target in target_modules:
        matched = [n for n in module_names if n.endswith(target) or target in n]
        if not matched:
            raise LoRAActivationError(f"Requested LoRA target module '{target}' was not found in model.")
        counts[target] = len(matched)
    return counts


def verify_trained_lora_pipeline(pipeline: Any, ckpt_dir: Path) -> dict[str, Any]:
    """Verify trained pipeline carries active PEFT LoRA adapters and valid checkpoint files."""
    from peft import PeftModel

    model = getattr(pipeline, "model", None)
    if not isinstance(model, PeftModel):
        raise LoRAActivationError(
            f"Expected PeftModel after LoRA fine-tuning, got {type(model).__name__}. Full fine-tuning occurred?"
        )
    if not getattr(model, "peft_config", None):
        raise LoRAActivationError("Trained PeftModel is missing `peft_config`.")

    trainable_params, total_params = model.get_nb_trainable_parameters()
    if trainable_params <= 0 or trainable_params >= total_params:
        raise LoRAActivationError(
            f"Invalid LoRA parameter ratio: trainable={trainable_params}, total={total_params}"
        )

    adapter_cfg_path = ckpt_dir / "adapter_config.json"
    adapter_weights_path = ckpt_dir / "adapter_model.safetensors"
    if not adapter_cfg_path.exists():
        raise LoRAActivationError(f"Missing LoRA adapter_config.json at {adapter_cfg_path}")
    if not adapter_weights_path.exists():
        # Fall back check for adapter_model.bin only if safetensors absent
        alt_bin = ckpt_dir / "adapter_model.bin"
        if not alt_bin.exists():
            raise LoRAActivationError(f"Missing LoRA adapter weights inside {ckpt_dir}")
        ckpt_bytes = alt_bin.stat().st_size
    else:
        ckpt_bytes = adapter_weights_path.stat().st_size

    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": float(100.0 * trainable_params / total_params),
        "adapter_checkpoint_bytes": int(ckpt_bytes),
        "adapter_config": adapter_cfg,
    }


def extract_trainer_loss_history(log_history: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    """Extract clean step-level train loss and eval_loss trajectory."""
    cleaned: list[dict[str, Any]] = []
    eval_losses: list[float] = []
    for entry in log_history:
        rec = {
            k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
            for k, v in entry.items()
        }
        cleaned.append(rec)
        if "eval_loss" in rec:
            eval_losses.append(float(rec["eval_loss"]))
    best_eval = min(eval_losses) if eval_losses else None
    return cleaned, best_eval


def run_chronos2_lora_finetuning(
    train_series: list[np.ndarray],
    validation_windows: np.ndarray,
    cfg: dict[str, Any],
    output_dir: Path,
    local_files_only: bool = False,
    allow_cpu_smoke: bool = False,
    num_steps_override: int | None = None,
) -> LoRAFinetuneResult:
    """Fine-tune `amazon/chronos-2` with LoRA via official `Chronos2Pipeline.fit()`."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if local_files_only:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    from transformers.trainer_callback import TrainerCallback

    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]
    seed = int(cfg["experiment"]["seed"])

    if str(model_cfg.get("finetune_mode", "lora")) != "lora":
        raise LoRAActivationError("Phase 4B requires finetune_mode='lora'.")
    if not train_series:
        raise ValueError("train_series must not be empty")
    if validation_windows.ndim != 3 or validation_windows.shape[1] != 1:
        raise ValueError(f"Expected validation_windows shape (N, 1, L), got {validation_windows.shape}")

    has_cuda = torch.cuda.is_available()
    num_steps = int(num_steps_override if num_steps_override is not None else train_cfg["num_steps"])
    if not has_cuda and bool(train_cfg.get("require_gpu_for_full_run", True)) and not allow_cpu_smoke:
        raise MissingGPUError(
            "No NVIDIA CUDA GPU detected. Per Phase 4B compute guardrails, full Chronos-2 LoRA fine-tuning "
            f"(num_steps={num_steps}) must run on a GPU runtime (e.g., Google Colab T4/L4/A100 using "
            "notebooks/phase_4b_chronos2_lora_colab.ipynb). Pass --smoke-test for a tiny local CPU verification run."
        )

    device = "cuda" if has_cuda else "cpu"
    from chronos import Chronos2Pipeline

    load_kwargs: dict[str, Any] = {"device_map": device}
    if local_files_only:
        load_kwargs["local_files_only"] = True
    base_pipeline = Chronos2Pipeline.from_pretrained(model_cfg["model_id"], **load_kwargs)

    target_modules = list(lora_cfg["target_modules"])
    target_counts = verify_peft_and_targets(base_pipeline.model, target_modules)

    history_capture: list[dict[str, Any]] = []
    best_ckpt_capture: dict[str, Any] = {"best_model_checkpoint": None, "best_metric": None}

    class _HistoryCaptureCallback(TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            history_capture.extend(list(state.log_history))
            best_ckpt_capture["best_model_checkpoint"] = state.best_model_checkpoint
            best_ckpt_capture["best_metric"] = state.best_metric

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = Path(cfg["outputs"]["adapter_dir"]).name

    eval_steps = int(train_cfg["eval_steps"])
    save_steps = int(train_cfg["save_steps"])
    logging_steps = int(train_cfg["logging_steps"])
    if allow_cpu_smoke and num_steps < eval_steps:
        eval_steps = num_steps
        save_steps = num_steps
        logging_steps = 1

    batch_size = int(train_cfg["batch_size"]) if not allow_cpu_smoke else min(int(train_cfg["batch_size"]), 4)
    # Chronos2Pipeline.fit builds eval_dataset with the same `batch_size`, so keep TrainingArguments aligned.
    eval_batch_size = batch_size
    optim_name = str(train_cfg["optim_gpu"] if has_cuda else train_cfg["optim_cpu"])

    lora_dict = {
        "r": int(lora_cfg["r"]),
        "lora_alpha": int(lora_cfg["lora_alpha"]),
        "lora_dropout": float(lora_cfg.get("lora_dropout", 0.05)),
        "bias": str(lora_cfg.get("bias", "none")),
        "target_modules": target_modules,
    }

    t0 = time.perf_counter()
    finetuned_pipeline = base_pipeline.fit(
        inputs=train_series,
        prediction_length=int(model_cfg["prediction_length"]),
        validation_inputs=validation_windows,
        finetune_mode="lora",
        lora_config=lora_dict,
        context_length=int(model_cfg["context_length"]),
        min_past=int(model_cfg["min_past"]),
        learning_rate=float(train_cfg["learning_rate"]),
        num_steps=num_steps,
        batch_size=batch_size,
        output_dir=output_dir,
        finetuned_ckpt_name=ckpt_name,
        callbacks=[_HistoryCaptureCallback()],
        seed=seed,
        per_device_eval_batch_size=eval_batch_size,
        logging_steps=logging_steps,
        eval_steps=eval_steps,
        save_steps=save_steps,
        lr_scheduler_type=str(train_cfg.get("lr_scheduler_type", "linear")),
        optim=optim_name,
        load_best_model_at_end=bool(train_cfg.get("load_best_model_at_end", True)),
        metric_for_best_model=str(train_cfg.get("metric_for_best_model", "eval_loss")),
    )
    elapsed = time.perf_counter() - t0

    adapter_dir = output_dir / ckpt_name
    verified = verify_trained_lora_pipeline(finetuned_pipeline, adapter_dir)
    cleaned_history, best_eval_from_hist = extract_trainer_loss_history(history_capture)
    best_eval_loss = (
        float(best_ckpt_capture["best_metric"])
        if best_ckpt_capture["best_metric"] is not None
        else best_eval_from_hist
    )

    # Verify adapter checkpoint reloads cleanly and merges without error
    reload_kwargs: dict[str, Any] = {"device_map": device}
    if local_files_only:
        reload_kwargs["local_files_only"] = True
    reloaded = Chronos2Pipeline.from_pretrained(str(adapter_dir), **reload_kwargs)
    _q, _med = reloaded.predict_quantiles(
        validation_windows[:2, :, : int(model_cfg["context_length"])],
        prediction_length=int(model_cfg["prediction_length"]),
        cross_learning=False,
    )
    if len(_med) != 2 or tuple(_med[0].shape) != (1, int(model_cfg["prediction_length"])):
        raise RuntimeError("Reloaded LoRA checkpoint failed post-save inference sanity check.")

    return LoRAFinetuneResult(
        adapter_dir=adapter_dir,
        output_dir=output_dir,
        total_params=verified["total_params"],
        trainable_params=verified["trainable_params"],
        trainable_pct=verified["trainable_pct"],
        target_modules_matched=target_counts,
        lora_config_summary=verified["adapter_config"],
        training_history=cleaned_history,
        best_model_checkpoint=best_ckpt_capture["best_model_checkpoint"],
        best_eval_loss=best_eval_loss,
        elapsed_seconds=elapsed,
        device=device,
        adapter_checkpoint_bytes=verified["adapter_checkpoint_bytes"],
    )
