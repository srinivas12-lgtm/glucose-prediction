"""Prepare de-identified Phase 4B Chronos-2 LoRA training and validation datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

from src.data.chronos2_finetune_data import prepare_phase4b_finetune_data


def verify_chronos2_dataset_sampling(
    train_series: list[np.ndarray],
    val_windows: np.ndarray,
    context_length: int = 16,
    prediction_length: int = 4,
    min_past: int = 16,
    output_patch_size: int = 16,
    batch_size: int = 8,
    seed: int = 42,
) -> dict[str, object]:
    """Verify exact `(B, 16)` context and `(B, 4)` target tensor shapes in Chronos2Dataset."""
    np.random.seed(seed)
    train_ds = Chronos2Dataset(
        inputs=train_series,
        context_length=context_length,
        prediction_length=prediction_length,
        batch_size=batch_size,
        output_patch_size=output_patch_size,
        min_past=min_past,
        mode=DatasetMode.TRAIN,
    )
    train_batch = next(iter(train_ds))
    val_ds = Chronos2Dataset(
        inputs=val_windows[:batch_size],
        context_length=context_length,
        prediction_length=prediction_length,
        batch_size=batch_size,
        output_patch_size=output_patch_size,
        mode=DatasetMode.VALIDATION,
    )
    val_batch = next(iter(val_ds))

    t_ctx = tuple(train_batch["context"].shape)
    t_tgt = tuple(train_batch["future_target"].shape)
    v_ctx = tuple(val_batch["context"].shape)
    v_tgt = tuple(val_batch["future_target"].shape)
    if t_ctx != (batch_size, context_length) or t_tgt != (batch_size, prediction_length):
        raise RuntimeError(f"Unexpected Chronos2Dataset TRAIN batch shapes: context={t_ctx}, target={t_tgt}")
    if v_ctx != (batch_size, context_length) or v_tgt != (batch_size, prediction_length):
        raise RuntimeError(f"Unexpected Chronos2Dataset VALIDATION batch shapes: context={v_ctx}, target={v_tgt}")

    return {
        "train_batch_context_shape": list(t_ctx),
        "train_batch_target_shape": list(t_tgt),
        "val_batch_context_shape": list(v_ctx),
        "val_batch_target_shape": list(v_tgt),
        "train_dataset_series_after_filter": len(train_ds.inputs),
        "val_dataset_windows": len(val_windows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare de-identified Phase 4B Chronos-2 LoRA data bundle")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/chronos2_lora.yaml"))
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    bundle_dir = PROJECT_ROOT / data_cfg["phase4b_bundle_dir"]
    bundle_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_phase4b_finetune_data(
        aligned_csv_path=PROJECT_ROOT / data_cfg["aligned_csv"],
        model_a_processed_dir=PROJECT_ROOT / data_cfg["model_a_processed_dir"],
        context_length=int(model_cfg["context_length"]),
        prediction_length=int(model_cfg["prediction_length"]),
        min_past=int(model_cfg["min_past"]),
        nominal_interval_minutes=float(data_cfg["nominal_interval_minutes"]),
        max_interval_jitter_minutes=float(data_cfg["max_interval_jitter_minutes"]),
    )

    sampling_check = verify_chronos2_dataset_sampling(
        train_series=data.train_series,
        val_windows=data.val_windows,
        context_length=int(model_cfg["context_length"]),
        prediction_length=int(model_cfg["prediction_length"]),
        min_past=int(model_cfg["min_past"]),
        batch_size=int(cfg["training"]["batch_size"]),
        seed=int(cfg["experiment"]["seed"]),
    )

    # Save de-identified continuous training series & validation/test windows (gitignored directory)
    np.savez_compressed(
        bundle_dir / "train_series.npz",
        **{f"s_{idx:04d}": arr for idx, arr in enumerate(data.train_series)},
    )
    np.savez_compressed(
        bundle_dir / "val_windows.npz",
        windows=data.val_windows,
        targets_30_60=data.val_targets_30_60,
    )
    data.val_metadata.to_csv(bundle_dir / "val_metadata.csv", index=False)

    manifest_rows = [
        {
            "split": seg.split,
            "cohort": seg.cohort,
            "pseudo_patient_id": seg.pseudo_patient_id,
            "pseudo_session_id": seg.pseudo_session_id,
            "segment_id": seg.segment_id,
            "length": int(len(seg.values)),
            "n_eligible_windows": seg.n_eligible_windows,
        }
        for seg in (*data.train_segments, *data.val_segments)
    ]
    pd.DataFrame(manifest_rows).to_csv(bundle_dir / "segment_manifest.csv", index=False)

    summary = {"stats": data.stats, "chronos2_dataset_check": sampling_check}
    (bundle_dir / "phase4b_data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Phase 4B bundle ready at {bundle_dir}: "
        f"train_series={data.stats['train']['n_series']} ({data.stats['train']['n_eligible_windows']} windows, {data.stats['train']['n_patients']} patients), "
        f"val_series={data.stats['val']['n_series']} ({data.stats['val_windows_count']} windows, {data.stats['val']['n_patients']} patients)"
    )


if __name__ == "__main__":
    main()
