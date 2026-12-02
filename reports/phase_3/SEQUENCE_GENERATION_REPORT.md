# Sequence Generation & Lookback Analysis Report (Phase 3)

## 1. Sequence Validity & Leakage Guarantees

Implemented in [sequence_generator.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/sequence_generator.py):
- Every input window `[t - (L - 1)*15m, ..., t]` must stay inside a single contiguous `segment_id >= 0` (zero missing CGM readings, zero gaps `> 15.05` min, zero short irregular steps, zero duplicate/invalid timestamps).
- Elapsed timestamp span across the `L` steps is verified against `(L - 1) * 15.0 min ± 30s`.
- Both `target_30m_mg_dl` (`t + 30 min`) and `target_60m_mg_dl` (`t + 60 min`) must be present and timestamp-aligned within the same `segment_id`.
- Input windows contain strictly causal observations at `<= anchor_timestamp` (zero future leakage).

---

## 2. Candidate Lookback Window Analysis

### 2.1 Full Cohort (`125` Sessions, `112` Base Patients, `128,157` Valid CGM Anchors)

| Lookback (min) | Steps (`15m`) | Valid Sequences | Discarded Anchors | Missing-Window Rate (%) | Retained (%) | Eligible Sessions | Eligible Patients |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `60` | `4` | 127,204 | 953 | 0.74% | 99.26% | 125 | 112 |
| `120` | `8` | 126,660 | 1,497 | 1.17% | 98.83% | 125 | 112 |
| **`240`** *(selected)* | **`16`** | **125,580** | **2,577** | **2.01%** | **97.99%** | **125** | **112** |
| `360` | `24` | 124,500 | 3,657 | 2.85% | 97.15% | 125 | 112 |
| `720` | `48` | 121,275 | 6,882 | 5.37% | 94.63% | 125 | 112 |

### 2.2 Matched Insulin-Observed Cohort (`80` Sessions, `71` Base Patients, `74,257` Valid CGM Anchors)

| Lookback (min) | Steps (`15m`) | Valid Sequences | Discarded Anchors | Missing-Window Rate (%) | Retained (%) | Eligible Sessions | Eligible Patients |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `60` | `4` | 73,640 | 617 | 0.83% | 99.17% | 80 | 71 |
| `120` | `8` | 73,288 | 969 | 1.30% | 98.70% | 80 | 71 |
| **`240`** *(selected)* | **`16`** | **72,592** | **1,665** | **2.24%** | **97.76%** | **80** | **71** |
| `360` | `24` | 71,896 | 2,361 | 3.18% | 96.82% | 80 | 71 |
| `720` | `48` | 69,823 | 4,434 | 5.97% | 94.03% | 80 | 71 |

### Selection Rationale (`240` Minutes / `16` Nominal Steps)
`240` minutes (`4` hours) was selected over shorter windows (`60`/`120` min, which yield more sequences) because a 4-hour lookback spans a realistic postprandial glucose excursion and rapid-acting subcutaneous/bolus insulin action profile (~3–5 hours) while retaining `97.99%` of full-cohort anchors and `97.76%` of matched-cohort anchors without dropping any session or patient.

---

## 3. Fair Evaluation Datasets Generated (`data/processed/`)

| Dataset Bundle | Cohort Scope | `X` Shape | `y` Shape | `train` / `val` / `test` Sequences | Sessions / Patients |
|---|---|---|---|---|---:|
| `model_a_full` | Full cohort | `(125580, 16, 1)` | `(125580, 2)` | `90,606` / `18,077` / `16,897` | `125` / `112` |
| `model_a_matched` | Matched to Model B | `(72592, 16, 1)` | `(72592, 2)` | `53,993` / `8,180` / `10,419` | `80` / `71` |
| `model_b_matched` | Insulin-observed sessions | `(72592, 16, 65)` | `(72592, 2)` | `53,993` / `8,180` / `10,419` | `80` / `71` |

> [!NOTE]
> **Updated in Phase 3.1:** `model_b_matched` expanded from `19` to `65` leakage-free features; sequence counts (`72,592` matched / `125,580` full) remain identical. See [UPDATED_SEQUENCE_REPORT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_3_1/UPDATED_SEQUENCE_REPORT.md).

Programmatic assertions in `build_matched_cohort_bundles()` verified 100% row-for-row equality of `pseudo_patient_id`, `session_id`, `anchor_timestamp`, `split`, and `y` targets between `model_a_matched` and `model_b_matched`.
