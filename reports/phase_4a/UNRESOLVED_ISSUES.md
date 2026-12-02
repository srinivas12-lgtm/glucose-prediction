# Phase 4A — Unresolved Issues, Limitations & Risks

1. **CPU-Only Local Compute Environment:**
   - The local machine has `8` logical CPU cores, `7.90 GB` total physical RAM, and no NVIDIA GPU (`nvidia-smi` unavailable).
   - While zero-shot `amazon/chronos-2` inference ran completely locally within `~0.83 GB` RSS (`228.25s` for `L=16`, `282.07s` for `L=32`, `339.08s` for `L=64`), Phase 4B gradient-based fine-tuning or LoRA adaptation will be substantially slower on CPU and may warrant a CUDA GPU environment (e.g., Google Colab) if multi-epoch full-dataset runs are required.

2. **Hugging Face `hf_xet` Transport Hang on Windows:**
   - Default `hf_xet` (`1.8.0`) transfer stalled with `0` downloaded bytes on this workstation/network.
   - `Chronos2ZeroShotForecaster` sets `HF_HUB_DISABLE_XET=1` (standard streaming HTTP) and `HF_HUB_OFFLINE=1` when `local_files_only=True` is passed.

3. **Univariate Context Limitation, Unconstrained Bounds & Negative 60m Drift:**
   - Strict Model A omits meals, carbohydrates, insulin, and oral medications. Zero-shot Chronos-2 exhibits a `-1.089 mg/dL` overall bias at `+60m` (`-9.812 mg/dL` in true `>180 mg/dL` windows) and underperforms Persistence on T1DM `+60m` at `16`-step context (`18.405` vs `18.187` MAE), though `64`-step context reverses this (`16.877` vs `18.101`).
   - Because zero-shot Chronos-2 outputs unconstrained continuous values without physiological range clamping, across the `33,794` predicted horizon values (`16,897 x 2`), predictions spanned `-22.72` to `506.24 mg/dL`, with `6` predictions `< 0 mg/dL` and `190` below the `39.6 mg/dL` sensor floor. Post-hoc physiological clamping or Phase 4B bounded fine-tuning should be evaluated before any downstream deployment.

4. **Non-Identical Sample Counts Across Context-Length Sensitivity Runs:**
   - `L=16` (`16,897`), `L=32` (`16,497`), and `L=64` (`15,742`) retain different counts because earlier anchors near contiguous-segment starts lack 32 or 64 prior uninterrupted 15-minute readings. Consequently, context-length comparisons are evaluated against Persistence on each context length's own matched subset rather than claiming strict row-for-row equivalence across lookback lengths.

5. **Upstream Phase 2/3 Dataset Caveats Carried Forward:**
   - Two T2DM raw Excel files omit explicit unit suffixes in headers (`mg/dL` inferred from numeric range per `configs/data.yaml`).
   - External source attribution / redistribution license in `DATASETS.md` remains `SOURCE / LICENSE NOT VERIFIED`.
   - `model_a_matched` (`72,592` windows) remains reserved for future fair Model A vs. Model B comparison and was intentionally not evaluated in Phase 4A.
