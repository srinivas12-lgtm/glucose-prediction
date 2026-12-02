# Phase 4B — Unresolved Issues, Limitations & Risks

1. **Full LoRA Fine-Tuning Pending External GPU Runtime:**
   - The local workstation is CPU-only (`8` logical cores, `7.90 GB` RAM, no NVIDIA GPU). Multi-epoch / `500`-step fine-tuning is intentionally blocked locally (`MissingGPUError`) and packaged in [`notebooks/phase_4b_chronos2_lora_colab.ipynb`](../../notebooks/phase_4b_chronos2_lora_colab.ipynb).
   - Therefore, no claim is made yet regarding whether LoRA fine-tuning outperforms Phase 4A zero-shot Chronos-2 until the Colab GPU run finishes and [`scripts/evaluate_phase4b.py`](../../scripts/evaluate_phase4b.py) evaluates the trained adapter on the locked test split.

2. **T1DM Subgroup Sample Size (`n = 2` Test Patients):**
   - Only `2` T1DM patients (`T1_62270509`, `T1_c6a17958`) exist in the locked test split (`2` in validation as well), limiting statistical precision for T1DM generalization even with patient-cluster bootstrapping.

3. **Chronos-2 Segment-Level Uniform Sampling Weighting in `TRAIN` Mode:**
   - `Chronos2Dataset` (`DatasetMode.TRAIN`) samples `input_idx` uniformly across the `92` continuous training series before sampling a time offset inside the chosen series. Short segments (`min_len = 52`) therefore receive the same selection weight per segment as long segments (`max_len = 1,339`). Segment-length frequency weighting was left unmodified inside the official `Chronos2Dataset` implementation.

4. **Dataset Source & License Governance Prior to Cloud Upload:**
   - As recorded in [`DATASETS.md`](../../DATASETS.md), upstream license/source verification remains `SOURCE / LICENSE NOT VERIFIED`. Users must verify permissible usage terms before uploading even the de-identified `data/processed/phase_4b/` bundle to Google Drive / Colab.

5. **Upstream Model A Constraint & Phase 4A Context Caveat:**
   - Strict Model A omits meals, carbohydrates, insulin, and oral medications. Primary `16`-step context (`240m`) remains fixed for unbiased comparison with Phase 4A; longer `64`-step fine-tuning remains deferred as a secondary future ablation.
