# GlucoPredict AI — Technical Design Document

## 1. Purpose

This document defines the detailed technical design for implementing the GlucoPredict AI blood-glucose forecasting system.

The system will:

- Process CGM/blood-glucose time-series data.
- Train an **LSTM baseline**.
- Train a **Temporal Fusion Transformer (TFT)** as the primary model.
- Forecast glucose at **30-minute and 60-minute horizons**.
- Evaluate model performance.
- Serve predictions through FastAPI.
- Store application metadata using PostgreSQL.
- Provide a React + TypeScript dashboard.
- Support Docker-based deployment.

This document describes implementation details, interfaces, data structures, training design, APIs, database design, testing, and deployment.

---

# 2. Design Principles

The implementation should follow these principles:

1. **Modular design**
2. **Separation of training and inference**
3. **No data leakage**
4. **Configuration-driven experiments**
5. **Reproducibility**
6. **Dataset-independent core pipeline**
7. **Testability**
8. **Minimal unnecessary complexity**
9. **No fabricated experimental results**
10. **Research dataset restrictions must be respected**

---

# 3. Repository Structure

Recommended repository:

```text
glucopredict-ai/
│
├── README.md
├── PRD.md
├── ARCHITECTURE.md
├── DESIGN.md
├── TECH_STACK.md
├── DATASETS.md
│
├── configs/
│   ├── data.yaml
│   ├── tft.yaml
│   └── lstm.yaml
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── models/
│   ├── lstm/
│   └── tft/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_data_validation.ipynb
│
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   ├── validator.py
│   │   └── adapters/
│   │
│   ├── preprocessing/
│   │   ├── cleaner.py
│   │   ├── missing_values.py
│   │   └── scaler.py
│   │
│   ├── features/
│   │   └── engineer.py
│   │
│   ├── datasets/
│   │   └── sequence.py
│   │
│   ├── models/
│   │   ├── lstm/
│   │   └── tft/
│   │
│   ├── training/
│   │   ├── train_lstm.py
│   │   └── train_tft.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   └── evaluate.py
│   │
│   └── inference/
│       └── predictor.py
│
├── api/
│   ├── main.py
│   ├── routes/
│   │   ├── health.py
│   │   ├── prediction.py
│   │   └── models.py
│   ├── schemas/
│   └── services/
│
├── database/
│   ├── models.py
│   └── schema.sql
│
├── frontend/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── api/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

# 4. Configuration Design

Configuration must be separated from application code.

Example:

```yaml
dataset:
  name: TBD
  patient_id_column: TBD
  timestamp_column: TBD
  glucose_column: TBD

forecast:
  horizons_minutes:
    - 30
    - 60

training:
  batch_size: 32
  epochs: 50
  learning_rate: 0.001
  seed: 42

sequence:
  lookback_minutes: TBD # To be finalized in Phase 3 for confirmed 15-min nominal CGM sampling
```

The `TBD` values must be filled after inspecting the selected dataset.

Do not invent column names.

---

# 5. Dataset Adapter Design

Different datasets may use different column names and formats.

Therefore, dataset-specific processing should be isolated.

Base interface:

```python
class DatasetAdapter:

    def load(self):
        pass

    def validate(self):
        pass

    def normalize(self):
        pass
```

Example structure:

```text
src/data/adapters/
├── base.py
├── shanghai_t2dm.py
└── diatrend.py
```

The rest of the ML pipeline should operate on a normalized representation.

---

# 6. Normalized Data Representation

The internal representation should conceptually contain:

```text
patient_id
timestamp
glucose
```

Additional fields may include:

```text
insulin
meal
activity
heart_rate
other_contextual_features
```

but only if they are actually available in the selected dataset.

---

# 7. Data Validation Design

Validation occurs before preprocessing and model training.

Validation checks:

```text
Required columns
       ↓
Timestamp validity
       ↓
Patient identifiers
       ↓
Glucose values
       ↓
Duplicate records
       ↓
Missing values
       ↓
Sampling intervals
       ↓
Patient coverage
```

The validation process should produce a machine-readable report.

Example:

```json
{
  "dataset": "TBD",
  "rows": 0,
  "patients": 0,
  "duplicate_rows": 0,
  "missing_glucose_percent": 0.0,
  "sampling_interval_minutes": null
}
```

Actual values must come from the dataset.

---

# 8. Preprocessing Design

Preprocessing pipeline:

```text
Raw Data
   ↓
Timestamp Parsing
   ↓
Sorting
   ↓
Duplicate Handling
   ↓
Invalid Value Handling
   ↓
Missing Value Handling
   ↓
Time Alignment
   ↓
Feature Transformation
   ↓
Scaling
   ↓
Processed Dataset
```

The preprocessing pipeline must be deterministic where possible.

---

# 9. Missing Data Design

The system must analyze missingness before deciding how to handle it.

Possible strategies:

- interpolation for short gaps
- forward filling where scientifically justified
- masking
- dropping invalid sequences
- excluding long gaps

The strategy must be documented and applied consistently.

Long gaps should not automatically be interpolated.

---

# 10. Sampling Frequency

The system should determine the actual CGM sampling interval from the selected dataset rather than assuming 5-minute sampling.

Phase 2 inspection of ShanghaiT1DM and ShanghaiT2DM confirmed a **nominal 15-minute** sampling interval (with rare 17–60 minute gaps and localized sub-second timestamp jitter):

```text
Timestamp 1 → 10:00
Timestamp 2 → 10:15
Timestamp 3 → 10:30

Nominal sampling interval = 15 minutes
```

The pipeline must not assume 5-minute sampling or assume every raw observation is strictly 15.0 minutes apart without timestamp alignment.

---

# 11. Feature Engineering Design

Features should be categorized as:

## 11.1 Target

Future glucose values.

## 11.2 Time-Varying Observed Features

Measurements known up to the prediction timestamp.

Examples may include:

```text
historical glucose
historical insulin
historical activity
historical meals
```

depending on dataset availability.

## 11.3 Known Future Features

Variables genuinely known at prediction time.

Examples could include calendar/time information.

## 11.4 Static Features

Patient-level characteristics that do not change over the sequence.

The exact feature list must be finalized after dataset inspection.

---

# 12. Target Construction

The model should predict future glucose.

Conceptually:

```text
Current Time = t

             Historical
                 │
                 ▼
─────────────── t ────────────────► Future
                                  │
                                  ├── t + 30 min
                                  │
                                  └── t + 60 min
```

The target should therefore represent future glucose values at the requested forecasting horizons.

---

# 13. Lookback Window

Initial configuration (to be finalized in Phase 3):

```yaml
sequence:
  lookback_minutes: TBD
```

The actual number of timesteps is derived from the aligned sampling interval:

```text
sequence_length =
lookback_minutes / sampling_interval_minutes
```

At the confirmed **15-minute nominal sampling interval** (when aligned to the regular grid):

```text
30-minute horizon = 2 nominal sampling steps
60-minute horizon = 4 nominal sampling steps
```

Final lookback window length, input step count, output tensor shape, and gap-handling policies will be decided in Phase 3 rather than assuming a 120-minute / 24-timestep or 5-minute design.

---

# 14. Train / Validation / Test Design

Random row-level splitting should not be used blindly for time-series data.

The project should use a documented strategy such as:

```text
Patient-level split
```

or:

```text
Chronological split
```

or a combination.

The selected strategy must be consistent with the project's research objective.

---

# 15. Data Leakage Prevention

The following information must never be included in model input:

```text
Future glucose
Future insulin
Future meal information
Future activity information
Any variable unavailable at prediction time
```

Scaling parameters must be fitted only on training data.

Correct:

```text
Training data
    ↓
Fit scaler
    ↓
Validation/Test/Inference
    ↓
Transform using training scaler
```

Incorrect:

```text
Entire dataset
    ↓
Fit scaler
    ↓
Split data
```

---

# 16. LSTM Baseline Design

The LSTM is the baseline model.

Input:

```text
batch × sequence_length × features
```

Architecture:

```text
Input
  ↓
LSTM
  ↓
Dropout
  ↓
Dense
  ↓
Prediction
```

The baseline should remain relatively simple.

Purpose:

> Establish a conventional recurrent forecasting baseline against which TFT can be evaluated.

---

# 17. TFT Model Design

TFT is the primary model.

High-level processing:

```text
Input Features
      ↓
Variable Selection
      ↓
Feature Embeddings
      ↓
Gated Residual Networks
      ↓
LSTM Encoder/Decoder
      ↓
Static Enrichment
      ↓
Multi-Head Attention
      ↓
Gating + Residual Connections
      ↓
Prediction Head
      ↓
Future Glucose
```

The project can use the established PyTorch Forecasting implementation.

---

# 18. Initial TFT Configuration

Initial configuration:

```yaml
model:
  hidden_size: 16
  attention_head_size: 2
  dropout: 0.1
  hidden_continuous_size: 8

training:
  learning_rate: 0.001
  batch_size: 32
  max_epochs: 50
```

These are initial experiment values, not final optimized values.

---

# 19. TFT Hyperparameter Tuning

After confirming that the baseline TFT trains successfully, tune:

```text
hidden_size
attention_head_size
dropout
learning_rate
batch_size
lookback window
```

Avoid tuning everything simultaneously.

Recommended order:

```text
1. Learning rate
2. Hidden size
3. Dropout
4. Attention heads
5. Lookback window
```

---

# 20. Training Pipeline

The training process:

```text
Processed Data
      ↓
Train/Validation Split
      ↓
TimeSeriesDataSet
      ↓
DataLoader
      ↓
TFT
      ↓
Training
      ↓
Validation
      ↓
Early Stopping
      ↓
Best Checkpoint
      ↓
Test Evaluation
```

---

# 21. Training Configuration

Example:

```yaml
seed: 42

training:
  batch_size: 32
  max_epochs: 50
  learning_rate: 0.001

early_stopping:
  enabled: true
  patience: 5

checkpoint:
  enabled: true
```

Training should be reproducible using a fixed random seed.

---

# 22. Model Checkpoint Design

Each trained model should have associated metadata.

Example:

```text
models/
└── tft/
    ├── model.ckpt
    ├── config.yaml
    ├── metadata.json
    └── metrics.json
```

Metadata:

```json
{
  "model": "tft",
  "version": "1.0.0",
  "dataset": "TBD",
  "lookback_minutes": "TBD",
  "forecast_horizons": [30, 60],
  "features": [],
  "metrics": {}
}
```

---

# 23. Evaluation Design

Primary metrics:

```text
MAE
RMSE
```

The evaluation pipeline should calculate metrics separately for each horizon.

Example:

```text
TFT

30-minute:
MAE
RMSE

60-minute:
MAE
RMSE
```

The same evaluation process must be applied to LSTM.

---

# 24. Model Comparison

The comparison table should have the following structure:

| Model | Horizon | MAE | RMSE |
| ----- | ------: | --: | ---: |
| LSTM  |  30 min | TBD |  TBD |
| TFT   |  30 min | TBD |  TBD |
| LSTM  |  60 min | TBD |  TBD |
| TFT   |  60 min | TBD |  TBD |

Do not fill these values until the experiments have actually been run.

---

# 25. Robustness Testing

The project should evaluate model behavior under imperfect data.

## Missing Data

```text
Normal Dataset
      ↓
Missing Data Scenario
      ↓
Prediction
      ↓
Metrics
```

## Irregular Sampling

Evaluate the effect of irregular timestamps where applicable.

## Insufficient History

The inference service must reject a request when insufficient historical observations are provided.

## Unseen Patients

If supported by the dataset, evaluate generalization to patients not present in training.

---

# 26. Inference Design

Inference flow:

```text
API Request
     ↓
Input Validation
     ↓
Timestamp Validation
     ↓
Feature Construction
     ↓
Preprocessing
     ↓
Sequence Generation
     ↓
Model Prediction
     ↓
Inverse Transformation
     ↓
Prediction Response
```

The inference pipeline must use the same preprocessing logic used during training.

---

# 27. FastAPI Design

Backend structure:

```text
api/
├── main.py
│
├── routes/
│   ├── health.py
│   ├── prediction.py
│   └── models.py
│
├── schemas/
│   ├── prediction.py
│   └── model.py
│
└── services/
    ├── inference.py
    ├── preprocessing.py
    └── model_loader.py
```

---

# 28. API Endpoints

## `GET /health`

Purpose:

> Verify that the backend is running.

Response:

```json
{
  "status": "ok"
}
```

---

## `GET /model-info`

Purpose:

> Return information about the currently available model.

Example:

```json
{
  "model": "tft",
  "version": "1.0.0",
  "horizons": [30, 60]
}
```

---

## `POST /predict`

Purpose:

> Generate a future glucose prediction.

Example request:

```json
{
  "model": "tft",
  "horizon_minutes": 30,
  "observations": [
    {
      "timestamp": "2026-01-01T10:00:00",
      "glucose": 120.0
    }
  ]
}
```

Example response:

```json
{
  "model": "tft",
  "model_version": "1.0.0",
  "horizon_minutes": 30,
  "prediction": 123.4
}
```

The actual request schema must be expanded based on the final model feature set.

---

# 29. API Error Design

Errors should use a consistent format.

Example:

```json
{
  "error": {
    "code": "INSUFFICIENT_HISTORY",
    "message": "Not enough historical observations for the requested forecast."
  }
}
```

Possible error codes:

```text
INVALID_INPUT
INVALID_TIMESTAMP
INSUFFICIENT_HISTORY
UNSUPPORTED_MODEL
UNSUPPORTED_HORIZON
MODEL_NOT_FOUND
MODEL_LOAD_ERROR
PREPROCESSING_ERROR
PREDICTION_ERROR
```

---

# 30. Database Design

The application database should remain minimal.

## Models Table

```text
models
--------------------
id
name
version
artifact_path
created_at
```

## Predictions Table

```text
predictions
--------------------
id
model_id
horizon_minutes
prediction
created_at
```

## Evaluations Table

```text
evaluations
--------------------
id
model_id
dataset
metric
value
created_at
```

Raw restricted research datasets should not be placed into PostgreSQL merely for convenience.

---

# 31. Frontend Design

Frontend structure:

```text
frontend/
└── src/
    ├── components/
    │   ├── GlucoseChart.tsx
    │   ├── ForecastCard.tsx
    │   ├── ModelSelector.tsx
    │   └── MetricTable.tsx
    │
    ├── pages/
    │   ├── Dashboard.tsx
    │   ├── Prediction.tsx
    │   └── Comparison.tsx
    │
    ├── services/
    │   └── api.ts
    │
    └── types/
        └── prediction.ts
```

---

# 32. Dashboard Design

The main dashboard should contain:

```text
┌──────────────────────────────────────────┐
│           GlucoPredict AI                │
├──────────────────────────────────────────┤
│                                          │
│  Current / Recent Glucose                │
│                                          │
├──────────────────────────────────────────┤
│                                          │
│          Glucose Forecast Chart           │
│                                          │
│      Historical ────────╲                │
│                          ╲──── Prediction │
│                                          │
├────────────────────┬─────────────────────┤
│  30 min Forecast   │  60 min Forecast   │
├────────────────────┴─────────────────────┤
│ Model: TFT                               │
└──────────────────────────────────────────┘
```

---

# 33. Model Comparison UI

The dashboard should allow users to compare:

```text
LSTM vs TFT
```

Example:

| Model | 30-min MAE | 30-min RMSE | 60-min MAE | 60-min RMSE |
| ----- | ---------: | ----------: | ---------: | ----------: |
| LSTM  |        TBD |         TBD |        TBD |         TBD |
| TFT   |        TBD |         TBD |        TBD |         TBD |

Only actual experiment results should be displayed.

---

# 34. Data Quality UI

Display:

- number of observations
- number of patients where applicable
- missing percentage
- sampling interval
- validation warnings
- available history

---

# 35. Logging Design

The backend should log:

```text
Request received
Model selected
Forecast horizon
Inference duration
Prediction success/failure
Error type
```

Do not log sensitive patient information unnecessarily.

---

# 36. Security Design

Use:

```text
.env
```

for secrets.

Example:

```text
DATABASE_URL=
API_SECRET=
```

`.env` must not be committed.

Use:

```text
.env.example
```

for documenting required environment variables.

---

# 37. Docker Design

The application should support:

```text
Frontend Container
        │
        ▼
Backend Container
        │
        ▼
Database Container
```

Example services:

```yaml
services:
  frontend:
    ...

  backend:
    ...

  database:
    ...
```

Training may remain a separate development process rather than running automatically inside the production container.

---

# 38. Testing Design

## Unit Tests

Test:

```text
Dataset validation
Preprocessing
Feature engineering
Sequence generation
Metrics
Model loading
Configuration
```

## Integration Tests

Test:

```text
FastAPI
   ↓
Preprocessing
   ↓
Model
   ↓
Prediction
```

## Frontend Tests

Test:

```text
Dashboard rendering
API loading
Prediction display
Error states
Charts
```

---

# 39. ML Validation Tests

Before accepting a trained model:

```text
[ ] No NaN inputs
[ ] No NaN predictions
[ ] Correct tensor dimensions
[ ] Correct sequence length
[ ] Correct forecast horizon
[ ] Checkpoint loads successfully
[ ] Preprocessing artifact loads
[ ] Predictions are in expected units
```

---

# 40. Reproducibility Design

Every experiment should record:

```text
experiment_id
dataset
dataset_version
model
model_version
features
lookback
forecast_horizon
random_seed
batch_size
learning_rate
epochs
training_time
MAE
RMSE
checkpoint_path
```

This information can be saved in `metrics.json` and/or the experiment database.

---

# 41. Implementation Phases

## Phase 1 — Dataset

Deliver:

- dataset adapter
- dataset inspection
- validation
- EDA
- preprocessing

---

## Phase 2 — Sequence Pipeline

Deliver:

- feature engineering
- target generation
- sequence generation
- train/validation/test splitting

---

## Phase 3 — LSTM

Deliver:

- LSTM implementation
- training
- validation
- checkpointing
- evaluation

---

## Phase 4 — TFT

Deliver:

- TimeSeriesDataSet
- TFT configuration
- training
- validation
- checkpointing
- evaluation

---

## Phase 5 — Model Comparison

Deliver:

- LSTM metrics
- TFT metrics
- 30-minute comparison
- 60-minute comparison
- robustness testing

---

## Phase 6 — FastAPI

Deliver:

- API application
- model loading
- prediction endpoint
- validation
- error handling

---

## Phase 7 — Database

Deliver:

- database connection
- models table
- predictions table
- evaluations table

---

## Phase 8 — React Dashboard

Deliver:

- dashboard
- glucose chart
- forecast chart
- model selector
- model comparison
- data quality view

---

## Phase 9 — Docker

Deliver:

- Dockerfile
- Docker Compose
- environment configuration
- integration testing

---

# 42. Definition of Done — ML

The ML system is complete when:

- [ ] Dataset loads successfully.
- [ ] Dataset validation works.
- [ ] Preprocessing works.
- [ ] Features are generated.
- [ ] Sequences are generated.
- [ ] Train/validation/test split is correct.
- [ ] LSTM trains successfully.
- [ ] TFT trains successfully.
- [ ] Model checkpoints are saved.
- [ ] 30-minute predictions work.
- [ ] 60-minute predictions work.
- [ ] MAE is calculated.
- [ ] RMSE is calculated.
- [ ] No data leakage is identified.
- [ ] Results are reproducible.

---

# 43. Definition of Done — Backend

- [ ] FastAPI starts.
- [ ] `/health` works.
- [ ] `/model-info` works.
- [ ] `/predict` works.
- [ ] Invalid inputs are rejected.
- [ ] Models load correctly.
- [ ] Predictions are returned correctly.
- [ ] Errors use a consistent format.
- [ ] Database integration works.

---

# 44. Definition of Done — Frontend

- [ ] React application starts.
- [ ] Dashboard loads.
- [ ] API connection works.
- [ ] Historical glucose is visualized.
- [ ] Forecast is visualized.
- [ ] 30-minute forecast is displayed.
- [ ] 60-minute forecast is displayed.
- [ ] LSTM/TFT comparison is displayed.
- [ ] Error states are handled.
- [ ] Data quality information is displayed.

---

# 45. Definition of Done — Deployment

- [ ] Docker build succeeds.
- [ ] Backend container starts.
- [ ] Frontend container starts.
- [ ] Database starts.
- [ ] Services communicate correctly.
- [ ] Environment variables work.
- [ ] End-to-end prediction works.

---

# 46. Agent Implementation Rules

Codex/Antigravity should follow these rules.

### Rule 1 — Inspect Before Coding

Inspect the actual dataset before implementing dataset-specific code.

### Rule 2 — Do Not Invent Columns

Never assume a column exists.

### Rule 3 — Do Not Invent Results

Metrics must only come from executed experiments.

### Rule 4 — Prevent Leakage

Never use future information as an input feature.

### Rule 5 — Reuse Components

Avoid duplicate preprocessing or inference logic.

### Rule 6 — Test Changes

Every significant module should have tests.

### Rule 7 — Keep Training Separate

Do not retrain the model for every API request.

### Rule 8 — Configuration First

Model and data parameters should be configurable.

### Rule 9 — Document Changes

Update documentation when architecture or interfaces change.

### Rule 10 — Respect Dataset Restrictions

Do not commit restricted datasets or redistribute them.

---

# 47. Recommended Implementation Order

The coding agent should implement the system in this exact general order:

```text
Repository
   ↓
Dataset Inspection
   ↓
Dataset Adapter
   ↓
Validation
   ↓
Preprocessing
   ↓
Feature Engineering
   ↓
Sequence Generation
   ↓
LSTM
   ↓
TFT
   ↓
Evaluation
   ↓
FastAPI
   ↓
Database
   ↓
React
   ↓
Docker
   ↓
Integration Tests
```

Do not start by building the React dashboard.

The ML pipeline should first demonstrate that:

```text
Dataset
   ↓
TFT
   ↓
Prediction
   ↓
Evaluation
```

works correctly.

---

# 48. Final Technical Design

The final implementation should follow:

```text
                    DATASET
                       │
                       ▼
               DATA VALIDATION
                       │
                       ▼
                PREPROCESSING
                       │
                       ▼
             FEATURE ENGINEERING
                       │
                       ▼
              SEQUENCE GENERATION
                       │
              ┌────────┴────────┐
              ▼                 ▼
            LSTM               TFT
          Baseline            Primary
              │                 │
              └────────┬────────┘
                       ▼
                  EVALUATION
                       │
                       ▼
                MODEL ARTIFACT
                       │
                       ▼
                    FastAPI
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
        PostgreSQL             React
                                 │
                                 ▼
                          Forecast Dashboard
```

---

# 49. Design Summary

The implementation prioritizes:

```text
Reliable Data
      ↓
Leakage-Free Pipeline
      ↓
Reproducible Training
      ↓
LSTM Baseline
      ↓
TFT Primary Model
      ↓
30/60-Minute Forecasting
      ↓
Objective Evaluation
      ↓
FastAPI Inference
      ↓
React Visualization
      ↓
Docker Deployment
```

The central technical objective is to build and evaluate a **TFT model trained on the project's selected CGM dataset**, while keeping LSTM as a baseline and providing a complete application around the ML pipeline.
