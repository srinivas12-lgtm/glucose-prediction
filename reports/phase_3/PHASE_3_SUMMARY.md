# Phase 3 Summary — Data Preprocessing & Pipeline Implementation

> [!NOTE]
> **Updated in Phase 3.1:** Model B was corrected from `19` features to `65` leakage-free, formulation- and medication-separated features (`(72592, 16, 65)`), removing `session_has_any_insulin_log` and `cgm_is_sensor_floor` and adding bilingual meal conflict handling (`19 passed in 17.69s`). See [PHASE_3_1_SUMMARY.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_3_1/PHASE_3_1_SUMMARY.md).

> [!IMPORTANT]
> **Academic Research Prototype Disclaimer:** GlucoPredict AI is an academic forecasting prototype, not a clinically validated medical device. It must not be used for medical diagnoses, treatment instructions, or insulin/medication dosing decisions.

---

## 1. Completed Phase 3 Scope

Implemented the complete, reproducible, leakage-safe Phase 3 preprocessing and sequence-generation pipeline for ShanghaiT1DM and ShanghaiT2DM without model training:

- **Schema Adapters:** [base.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/adapters/base.py), [shanghai_t1dm.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/adapters/shanghai_t1dm.py), [shanghai_t2dm.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/adapters/shanghai_t2dm.py)
- **Canonical Data Schemas:** [schema.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/schema.py) (`CGMObservation`, `MealEvent`, `InsulinEvent`, `MedicationEvent`, `SchemaMappingRecord`)
- **Validation & Conservative Cleaning:** [validation.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/validation.py), [cleaning.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/cleaning.py)
- **Event Parsers:** [meal_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/meal_parser.py), [insulin_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/insulin_parser.py), [medication_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/medication_parser.py)
- **Timestamp Alignment & Patient Splitting:** [timestamps.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/timestamps.py), [splitting.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/splitting.py)
- **Separated Feature Pipelines:** [model_a.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/features/model_a.py) (`build_model_a_dataset()`), [model_b.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/features/model_b.py) (`build_model_b_dataset()`)
- **Sequence Generation & Orchestration:** [sequence_generator.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/sequence_generator.py), [pipeline.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/pipeline.py), [preprocess_datasets.py](file:///d:/OneDrive/Desktop/glucose%20prediction/scripts/preprocess_datasets.py), [generate_sequences.py](file:///d:/OneDrive/Desktop/glucose%20prediction/scripts/generate_sequences.py), [data.yaml](file:///d:/OneDrive/Desktop/glucose%20prediction/configs/data.yaml)

---

## 2. Key Verified Outputs

| Pipeline Stage | Result |
|---|---|
| Sessions & Patients Loaded | `125` sessions (`16` T1DM, `109` T2DM) across `112` unique base patients (`12` T1DM, `100` T2DM) |
| Total Rows & Valid CGM Readings | `128,170` rows; `128,157` valid CGM readings (`13` missing CGM preserved as `NaN`; `485` `39.6 mg/dL` sensor-floor readings preserved) |
| Timestamp Alignment | `127,612` anchor rows with both `30`-min and `60`-min timestamp-aligned targets across `137` contiguous segments |
| Patient-Disjoint Splits (`seed=42`) | `train`: `78` patients (`87` sessions), `val`: `17` patients (`18` sessions), `test`: `17` patients (`20` sessions) — **0** patient overlap |
| Selected Lookback Configuration | `240` minutes (`16` nominal 15-min steps) |
| `model_a_full` Sequences | `125,580` (`X`: `(125580, 16, 1)`, `y`: `(125580, 2)`) across `125` sessions / `112` patients |
| `model_a_matched` Sequences | `72,592` (`X`: `(72592, 16, 1)`, `y`: `(72592, 2)`) across `80` sessions / `71` patients |
| `model_b_matched` Sequences | `72,592` (`X`: `(72592, 16, 65)`, `y`: `(72592, 2)`) — 100% anchor- & target-identical to `model_a_matched` |
| Automated Tests (`pytest tests/ -v`) | **`19 passed in 17.69s`** (`12` Phase 3/3.1 unit/integration + `7` Phase 2/2.1 unit tests, synthetic fixtures only) |
