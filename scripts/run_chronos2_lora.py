"""CLI entrypoint for Phase 4B Chronos-2 LoRA fine-tuning with CPU/GPU guardrails."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.chronos2_finetuning import MissingGPUError, run_chronos2_lora_finetuning


def _load_phase4b_bundle(bundle_dir: Path) -> tuple[list[np.ndarray], np.ndarray]:
    train_npz_path = bundle_dir / "train_series.npz"
    val_npz_path = bundle_dir / "val_windows.npz"
    if not train_npz_path.exists() or not val_npz_path.exists():
        raise FileNotFoundError(
            f"Missing Phase 4B bundle under {bundle_dir}. Run scripts/prepare_phase4b_data.py first."
        )
    with np.load(train_npz_path) as tz:
        train_series = [tz[k].astype(np.float32) for k in sorted(tz.files)]
    with np.load(val_npz_path) as vz:
        val_windows = vz["windows"].astype(np.float32)
    return train_series, val_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Chronos-2 with LoRA for Model A glucose forecasting")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/chronos2_lora.yaml"))
    parser.add_argument("--smoke-test", action="store_true", help="Run tiny local verification fit")
    parser.add_argument("--max-val-windows", type=int, default=None, help="Limit validation windows (smoke test)")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bundle_dir = PROJECT_ROOT / cfg["data"]["phase4b_bundle_dir"]
    train_series, val_windows = _load_phase4b_bundle(bundle_dir)

    if args.max_val_windows is not None:
        val_windows = val_windows[: int(args.max_val_windows)]
    elif args.smoke_test:
        val_windows = val_windows[:128]

    ckpt_root = PROJECT_ROOT / cfg["outputs"]["checkpoint_root"]
    if args.smoke_test:
        ckpt_root = ckpt_root / "smoke_test"

    num_steps_override = int(cfg["training"]["smoke_test_num_steps"]) if args.smoke_test else None

    try:
        res = run_chronos2_lora_finetuning(
            train_series=train_series,
            validation_windows=val_windows,
            cfg=cfg,
            output_dir=ckpt_root,
            local_files_only=bool(args.local_files_only),
            allow_cpu_smoke=bool(args.smoke_test),
            num_steps_override=num_steps_override,
        )
    except MissingGPUError as exc:
        print(f"[HALTED] {exc}", file=sys.stderr)
        sys.exit(2)

    import chronos, peft, torch, transformers

    summary = {
        "mode": "smoke_test" if args.smoke_test else "full_lora_finetuning",
        "model_id": cfg["model"]["model_id"],
        "device": res.device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "chronos": getattr(chronos, "__version__", "installed"),
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "total_params": res.total_params,
        "trainable_params": res.trainable_params,
        "trainable_pct": res.trainable_pct,
        "target_modules_matched": res.target_modules_matched,
        "lora_config": res.lora_config_summary,
        "best_model_checkpoint": res.best_model_checkpoint,
        "best_eval_loss": res.best_eval_loss,
        "elapsed_seconds": res.elapsed_seconds,
        "adapter_dir": str(res.adapter_dir),
        "adapter_checkpoint_bytes": res.adapter_checkpoint_bytes,
        "n_val_windows_evaluated": int(len(val_windows)),
        "training_history": res.training_history,
    }
    meta_name = "smoke_training_run.json" if args.smoke_test else "training_run.json"
    (ckpt_root / meta_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Chronos-2 LoRA run complete ({summary['mode']}, device={res.device}): "
        f"trainable={res.trainable_params:,}/{res.total_params:,} ({res.trainable_pct:.4f}%), "
        f"best_eval_loss={res.best_eval_loss}, elapsed={res.elapsed_seconds:.2f}s"
    )


if __name__ == "__main__":
    main()
