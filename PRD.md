PRD — AI-Based Blood Glucose Forecasting System

**Version:** 1.0
**Status:** Implementation Ready
**Project Type:** Research + AI/ML + Full-Stack Application
**Primary Models:** LSTM Baseline + Simplified Temporal Fusion Transformer (TFT)
**Primary Forecast Horizons:** 30 minutes and 60 minutes
**Backend:** FastAPI
**Frontend:** React + TypeScript
**Database:** PostgreSQL
**Deployment:** Docker / Docker Compose
**Target Development Time:** \~1 month
**Team Size:** 5 members

---

# 1. Product Overview

## 1.1 Product Name

**AI-Based Blood Glucose Forecasting and Monitoring System**

Working name:

> **GlucoPredict AI**

The name can be changed later.

---

# 2. Problem Statement

People using continuous glucose monitoring (CGM) systems receive information about their current glucose level, but forecasting future glucose values can provide additional information about the expected short-term trend.

This project aims to develop an academic prototype that uses historical glucose measurements and available contextual features to forecast future blood glucose values.

The system will compare:

1. **LSTM** as a baseline time-series model.
2. **Simplified Temporal Fusion Transformer (TFT)** as the primary model.

The system will support short-term multi-horizon forecasting, primarily:

- 30-minute prediction
- 60-minute prediction

The project will also evaluate model robustness under realistic data-quality problems such as missing and irregular CGM observations.

---

# 3. Important Medical Disclaimer

This project is an **academic and research prototype**.

It is NOT:

- a medical device
- a diagnostic system
- a treatment system
- an insulin-dosing system
- a replacement for a healthcare professional
- a clinically validated decision-support system

The application must not provide medical treatment instructions or insulin dosage recommendations.

Predictions must be presented as **research forecasts**, not medical advice.

---

# 4. Project Objectives

## O1 — Build a reliable glucose forecasting pipeline

Create an end-to-end pipeline:

```text
Dataset
   ↓
Validation
   ↓
Preprocessing
   ↓
Feature Engineering
   ↓
Sequence Generation
   ↓
Model Training
   ↓
Prediction
   ↓
Evaluation
```

## O2 — Build an LSTM baseline

Implement an LSTM model for glucose forecasting.

## O3 — Build a simplified TFT model

Implement a simplified Temporal Fusion Transformer suitable for the available dataset and project timeline.

## O4 — Compare the models

Compare LSTM and TFT using appropriate forecasting metrics.

## O5 — Evaluate robustness

Test model behavior with:

- missing values
- irregular timestamps
- incomplete history
- sudden glucose changes
- unseen patients

## O6 — Build a usable application

Expose the trained model through FastAPI and create a React dashboard for visualization.

## O7 — Make the project reproducible

All experiments should be reproducible through documented configurations, random seeds, model versions and dataset versions.

---

# 5. Target Users

## Primary User

A student/researcher using the system for:

- glucose forecasting research
- model comparison
- experimentation
- visualization
- academic demonstration

## Secondary User

Project evaluator/faculty member who wants to:

- view predictions
- compare models
- inspect metrics
- understand the system architecture

---

# 6. Goals

### Must Have

- [ ] Dataset ingestion
- [ ] Data validation
- [ ] Data preprocessing
- [ ] Feature engineering
- [ ] Sequence generation
- [ ] LSTM model
- [ ] Simplified TFT model
- [ ] 30-minute forecasting
- [ ] 60-minute forecasting
- [ ] Model evaluation
- [ ] Robustness testing
- [ ] FastAPI backend
- [ ] React dashboard
- [ ] PostgreSQL/SQLite-compatible development database
- [ ] Docker support
- [ ] Documentation
- [ ] Automated tests

### Should Have

- [ ] Prediction confidence/interval visualization
- [ ] Model comparison dashboard
- [ ] Experiment tracking
- [ ] Cross-dataset validation
- [ ] Model versioning

### Could Have

- [ ] Additional model such as GRU/TCN
- [ ] Advanced experiment tracking
- [ ] Cloud deployment
- [ ] Additional datasets
- [ ] Advanced interpretability visualizations

---

# 7. Non-Goals

The MVP will NOT implement:

- insulin dosage recommendations
- automated medical decisions
- disease diagnosis
- treatment recommendations
- real-time CGM hardware integration
- production clinical deployment
- patient-facing medical alerts
- autonomous healthcare decisions

---

# 8. Dataset Strategy

## 8.1 Primary Dataset

The project should begin with an accessible CGM dataset such as **ShanghaiT2DM**, subject to verification of current access and licensing.

The implementation must NOT hard-code assumptions about dataset structure.

Before preprocessing, create a dataset inspection script that determines:

- file format
- columns
- patient identifiers
- timestamp fields
- glucose fields
- available contextual variables
- sampling frequency
- missing values
- duplicate records

## 8.2 Secondary Dataset

**DiaTrend** may be used for additional validation if appropriate access is obtained.

Its use must depend on verified access permissions.

## 8.3 Dataset Rules

The system must:

- never commit raw datasets to Git
- never expose private/controlled-access data
- document dataset source
- document dataset version
- document license/access conditions
- separate raw and processed data
- avoid data leakage

---

# 9. Dataset Directory

```text
data/
├── raw/
│   └── .gitkeep
│
├── interim/
│   └── .gitkeep
│
├── processed/
│   └── .gitkeep
│
└── README.md
```

Raw datasets must be excluded from Git using `.gitignore`.

---

# 10. Data Pipeline Requirements

## FR-DATA-001 — Data Ingestion

The system shall load supported dataset formats into a normalized internal representation.

## FR-DATA-002 — Schema Validation

The system shall validate:

- required columns
- timestamp validity
- numerical ranges
- patient IDs
- duplicate records

## FR-DATA-003 — Timestamp Processing

The system shall:

- parse timestamps
- sort chronologically
- detect duplicate timestamps
- identify irregular intervals

## FR-DATA-004 — Missing Data Analysis

The system shall report:

- percentage of missing values
- missing intervals
- missing values per patient
- missing values per feature

## FR-DATA-005 — Data Cleaning

The system shall provide configurable handling for:

- duplicates
- invalid values
- missing timestamps
- missing glucose measurements

## FR-DATA-006 — Patient-Aware Splitting

Training, validation and testing must avoid leakage between patient records where appropriate.

Recommended structure:

```text
Train patients
      ↓
Validation patients
      ↓
Test patients
```

If the research design requires chronological within-patient splitting, document the methodology explicitly.

---

# 11. Feature Engineering

Features shall be classified into:

## Static Features

Examples where available:

- patient characteristics
- diabetes type
- demographic information

## Time-Varying Features

Examples:

- glucose
- insulin
- carbohydrates
- meals
- activity
- heart rate

Only features actually available in the selected dataset may be used.

## Temporal Features

Potential features:

- hour of day
- day of week
- elapsed time
- time since meal
- time since insulin

Any feature that could contain future information must be rejected to prevent leakage.

---

# 12. Sequence Generation

The model shall convert continuous time-series data into supervised learning sequences.

Conceptual structure:

```text
Historical Window
───────────────────────────►
t-120 ... t-115 ... t
                       │
                       ▼
                 Prediction
                       │
                 ┌─────┴─────┐
                 ▼           ▼
               +30 min     +60 min
```

The exact number of timesteps shall be calculated from the verified dataset sampling interval.

Phase 2 inspection of ShanghaiT1DM and ShanghaiT2DM confirmed a **nominal 15-minute** CGM sampling interval (with rare 17–60 minute gaps and localized sub-second timestamp jitter). When timestamps are aligned to the regular 15-minute grid:

```text
30-minute forecast horizon = 2 nominal sampling steps
60-minute forecast horizon = 4 nominal sampling steps
```

Final lookback window length, sequence construction, and gap-handling policies will be determined in Phase 3 and must be derived from configuration rather than hard-coded (avoiding outdated 5-minute / 24-step assumptions).

---

# 13. Model Requirements

# 13.1 LSTM Baseline

The LSTM model shall:

- accept sequential input
- process historical glucose/features
- produce future glucose predictions
- support configurable forecasting horizon
- support configurable hidden size
- support configurable number of layers
- support dropout

Example conceptual architecture:

```text
Input Sequence
      ↓
LSTM
      ↓
Dropout
      ↓
Dense Layer
      ↓
Prediction
```

---

# 13.2 Simplified TFT

The TFT shall be the primary research model.

The implementation should preserve the key conceptual components of TFT without unnecessarily reproducing every research-level implementation detail.

Conceptual architecture:

```text
Input Features
      ↓
Feature Embedding
      ↓
Variable Selection
      ↓
Gated Residual Processing
      ↓
Temporal/Recurrent Processing
      ↓
Attention
      ↓
Gating + Residual
      ↓
Prediction Head
      ↓
Future Glucose
```

The implementation must clearly document which TFT components are implemented and which are simplified.

---

# 14. Model Input

The model input shall support, where available:

```text
glucose
insulin
meal/carbohydrate
activity
heart rate
temporal features
static patient features
```

The actual feature list must be determined after dataset inspection.

Do not create synthetic features merely to fill the architecture.

---

# 15. Model Output

The MVP shall support:

```text
30-minute prediction
60-minute prediction
```

Output example:

```json
{
  "prediction_horizon_minutes": 30,
  "predicted_glucose": 123.4,
  "model": "tft",
  "model_version": "tft-v1"
}
```

For multi-step forecasting, the implementation may return a sequence of future values rather than only the endpoint.

---

# 16. Training Requirements

## FR-ML-001

Training shall be executable through a command such as:

```bash
python -m src.training.train --model lstm
```

and:

```bash
python -m src.training.train --model tft
```

## FR-ML-002

Training configuration shall be externalized.

Example:

```text
configs/
├── lstm.yaml
└── tft.yaml
```

## FR-ML-003

Training must support:

- random seed
- batch size
- learning rate
- epochs
- optimizer
- loss
- early stopping
- checkpointing

## FR-ML-004

The best model checkpoint shall be saved.

## FR-ML-005

Training logs shall include:

- epoch
- training loss
- validation loss
- learning rate
- best checkpoint

---

# 17. Model Evaluation

The primary metrics should include:

- MAE
- RMSE

Additional metrics may include:

- MAPE where mathematically appropriate
- MARD where appropriate
- quantile loss if probabilistic forecasting is implemented
- clinically relevant error-grid analysis if justified by the selected dataset and project scope

Do not report metrics that have not actually been calculated.

---

# 18. Required Model Comparison

The final experiment must compare:

| Model | Horizon |           MAE |          RMSE |
| ----- | ------- | ------------: | ------------: |
| LSTM  | 30 min  | Actual result | Actual result |
| TFT   | 30 min  | Actual result | Actual result |
| LSTM  | 60 min  | Actual result | Actual result |
| TFT   | 60 min  | Actual result | Actual result |

No fabricated values are permitted.

---

# 19. Robustness Testing

The system shall test at least:

## Test 1 — Missing Values

Simulate or identify missing CGM observations.

Evaluate model performance before and after missing data.

## Test 2 — Irregular Sampling

Test sequences with irregular timestamp intervals.

## Test 3 — Short History

Verify that the API rejects requests that do not contain enough historical data.

## Test 4 — Invalid Input

Test:

- null values
- invalid timestamps
- invalid numeric values
- missing required fields

## Test 5 — Unseen Patient

Evaluate whether the model can process a patient not seen during training when the experimental design permits this.

---

# 20. Model Storage

Recommended structure:

```text
models/
├── lstm/
│   └── best_model.pt
│
└── tft/
    └── best_model.pt
```

Model metadata should be stored alongside the model.

Example:

```json
{
  "model_name": "tft",
  "version": "1.0.0",
  "dataset": "dataset-name",
  "features": [],
  "lookback_minutes": "TBD (configured in Phase 3)",
  "forecast_horizons": [30, 60],
  "metrics": {}
}
```

---

# 21. Backend

## Technology

FastAPI + Python.

## Backend Responsibilities

- validate requests
- load model
- preprocess inference data
- perform prediction
- return prediction
- save prediction metadata
- expose model information
- expose historical results

---

# 22. API Requirements

## FR-API-001

### GET `/health`

Returns service status.

Example:

```json
{
  "status": "ok"
}
```

## FR-API-002

### GET `/model-info`

Returns currently loaded model information.

## FR-API-003

### POST `/predict`

Accepts historical observations and returns predictions.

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

## FR-API-004

The API shall reject insufficient historical data.

## FR-API-005

The API shall validate numerical and timestamp inputs.

## FR-API-006

The API shall return meaningful error messages.

---

# 23. Frontend

## Technology

```text
React
TypeScript
Vite
Charting library
```

## Main Pages

### Dashboard

Display:

- latest glucose
- recent trend
- 30-minute forecast
- 60-minute forecast
- selected model
- model version

### Prediction Chart

Display:

```text
Historical glucose
        +
Predicted glucose
```

Differentiate actual and predicted data visually.

### Model Comparison

Display:

```text
LSTM
vs
TFT
```

with:

- MAE
- RMSE
- horizon
- dataset

### Data Quality

Display:

- missing values
- number of observations
- sampling interval
- data quality warnings

---

# 24. Database

PostgreSQL is the preferred production database.

SQLite may be used for lightweight local development if necessary.

Suggested tables:

```text
patients
glucose_readings
input_events
predictions
models
experiments
evaluation_results
```

The schema must be kept minimal for the MVP.

---

# 25. Database Requirements

## FR-DB-001

Store prediction records.

## FR-DB-002

Store model metadata.

## FR-DB-003

Store experiment metrics.

## FR-DB-004

Do not store unnecessary personal information.

## FR-DB-005

Raw controlled-access research datasets must not be copied into the application database unless permitted and necessary.

---

# 26. System Architecture

```mermaid
flowchart TD

    A[Research Dataset] --> B[Data Ingestion]

    B --> C[Data Validation]

    C --> D[Preprocessing]

    D --> E[Feature Engineering]

    E --> F[Sequence Generation]

    F --> G[LSTM Baseline]

    F --> H[Simplified TFT]

    G --> I[Evaluation]

    H --> I

    I --> J[Model Selection / Comparison]

    J --> K[Model Registry]

    K --> L[FastAPI Inference Service]

    L --> M[(PostgreSQL)]

    L --> N[React Frontend]

    N --> O[Dashboard]
```

---

# 27. ML Architecture

```mermaid
flowchart TD

    A[Historical CGM Data] --> B[Preprocessing]

    B --> C[Feature Engineering]

    C --> D[Sequence Generator]

    D --> E[LSTM]

    D --> F[TFT]

    E --> G[30 / 60 min Forecast]

    F --> H[30 / 60 min Forecast]

    G --> I[Evaluation]

    H --> I

    I --> J[MAE / RMSE / Robustness]

    J --> K[Best Model]
```

---

# 28. Repository Structure

```text
glucopredict-ai/
│
├── README.md
├── PRD.md
├── DESIGN.md
├── TECH_STACK.md
├── DATASETS.md
├── MODEL_TRAINING.md
│
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
│
├── configs/
│   ├── lstm.yaml
│   └── tft.yaml
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_data_validation.ipynb
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── features/
│   ├── datasets/
│   ├── models/
│   │   ├── lstm/
│   │   └── tft/
│   ├── training/
│   ├── evaluation/
│   └── inference/
│
├── api/
│   ├── main.py
│   ├── routes/
│   └── schemas/
│
├── frontend/
│   └── ...
│
├── database/
│   └── schema.sql
│
├── tests/
│
├── models/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .gitignore
```

---

# 29. Docker

The project should support:

```bash
docker compose up
```

Services:

```text
frontend
backend
database
```

ML training may run separately from the production inference containers.

---

# 30. Testing Requirements

## Unit Tests

Test:

- preprocessing
- feature generation
- sequence generation
- model input shapes
- API validation
- database operations

## Integration Tests

Test:

```text
Frontend
 ↓
FastAPI
 ↓
Model
 ↓
Database
```

## ML Tests

Verify:

- model loads
- inference works
- output shape is correct
- no NaN prediction
- deterministic inference where expected

---

# 31. Security Requirements

The application must:

- validate all API inputs
- avoid storing unnecessary personal data
- keep credentials in environment variables
- never commit secrets
- never commit controlled-access datasets
- never expose database credentials
- use `.env.example`

Example:

```text
DATABASE_URL=
MODEL_PATH=
ENVIRONMENT=
```

---

# 32. Logging

The backend shall log:

- API request status
- inference duration
- model version
- errors

It must NOT log sensitive raw patient data unnecessarily.

---

# 33. Observability

Minimum MVP monitoring:

```text
API health
Model loading status
Prediction latency
Prediction errors
Database connection
```

Optional:

- MLflow
- TensorBoard
- experiment tracking

---

# 34. Team Structure

## Member 1 — Data & Research

Responsibilities:

- paper analysis
- dataset access
- dataset documentation
- EDA
- data quality

## Member 2 — Data Pipeline

Responsibilities:

- preprocessing
- feature engineering
- sequence generation
- dataset loaders

## Member 3 — ML

Responsibilities:

- LSTM
- TFT
- training
- evaluation
- robustness experiments

## Member 4 — Backend/MLOps

Responsibilities:

- FastAPI
- model loading
- database
- Docker
- integration

## Member 5 — Frontend

Responsibilities:

- React
- charts
- dashboard
- API integration
- UI testing

---

# 35. One-Month Milestones

## Week 1 — Foundation

Deliver:

- repository
- dataset
- EDA
- preprocessing
- sequence generation
- baseline pipeline

Definition of Done:

```text
Raw dataset
   ↓
Processed dataset
   ↓
Model-ready sequences
```

works reproducibly.

---

# Week 2 — ML

Deliver:

- LSTM
- simplified TFT
- training pipeline
- checkpoints

Definition of Done:

Both models train successfully on a small development subset and produce valid predictions.

---

# Week 3 — Evaluation + Backend

Deliver:

- model comparison
- robustness tests
- FastAPI
- database
- inference pipeline

Definition of Done:

```text
POST /predict
```

returns a valid prediction from a saved model.

---

# Week 4 — Frontend + Integration

Deliver:

- React dashboard
- prediction visualization
- model comparison
- Docker
- integration tests
- final documentation

Definition of Done:

```text
docker compose up
```

starts the application and the complete prediction workflow functions.

---

# 36. Definition of Done

The project is complete when:

- [ ] Dataset pipeline works
- [ ] Dataset access/license is documented
- [x] No raw restricted dataset is committed
- [ ] LSTM trains
- [ ] TFT trains
- [ ] Predictions are generated
- [ ] 30-minute forecast works
- [ ] 60-minute forecast works
- [ ] MAE calculated
- [ ] RMSE calculated
- [ ] Robustness experiments completed
- [ ] API works
- [ ] Database works
- [ ] React dashboard works
- [ ] Docker works
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] README is complete
- [x] Architecture documentation is complete
- [ ] No fabricated experimental results
- [ ] Medical disclaimer is visible

---

# 37. Acceptance Criteria

## AC-001

Given valid historical glucose data, the system returns a prediction.

## AC-002

The system rejects insufficient historical observations.

## AC-003

LSTM and TFT can be trained using the same preprocessing pipeline.

## AC-004

The system reports MAE and RMSE for both models.

## AC-005

The dashboard displays actual and predicted glucose values.

## AC-006

The API returns model name and model version.

## AC-007

The system handles missing input values according to the configured preprocessing strategy.

## AC-008

The system does not leak future information into model features.

## AC-009

The project can be started locally using documented commands.

## AC-010

The complete application can be started through Docker Compose.

---

# 38. Risks

| Risk                           | Impact   | Mitigation                        |
| ------------------------------ | -------- | --------------------------------- |
| Dataset access delay           | High     | Start with accessible dataset     |
| TFT complexity                 | High     | Use simplified TFT                |
| Poor dataset quality           | High     | Build validation pipeline         |
| Data leakage                   | Critical | Patient/temporal split            |
| Insufficient training data     | High     | Use appropriate sequence strategy |
| Training time                  | Medium   | Start with small experiments      |
| Integration delays             | Medium   | API contract early                |
| Frontend delays                | Medium   | Build backend API first           |
| Model underperformance         | Medium   | Maintain LSTM baseline            |
| Controlled dataset unavailable | High     | Maintain backup dataset           |

---

# 39. Implementation Rules for Codex / Antigravity

The coding agents must follow these rules.

## Rule 1 — Inspect before modifying

Before writing code:

1. Inspect repository.
2. Inspect existing files.
3. Read PRD.
4. Identify current implementation state.
5. Create a plan.
6. Then modify files.

---

## Rule 2 — Work incrementally

Do not generate the entire application in one uncontrolled operation.

Implement in milestones:

```text
Milestone 1
Data

Milestone 2
ML

Milestone 3
Backend

Milestone 4
Frontend

Milestone 5
Integration
```

---

## Rule 3 — Test after every major change

After implementing a component:

```text
Implement
 ↓
Run tests
 ↓
Fix errors
 ↓
Run tests again
 ↓
Commit/checkpoint
```

---

## Rule 4 — Never invent dataset structure

If the dataset is unavailable:

Do NOT invent its columns.

Instead:

```text
Create dataset adapter interface
        ↓
Wait for actual dataset
        ↓
Inspect actual schema
        ↓
Implement adapter
```

---

## Rule 5 — Never invent ML results

Agents must never write:

```text
TFT achieved 95% accuracy
```

unless the result was actually obtained experimentally.

Use:

```text
TBD
```

until experiments are complete.

---

## Rule 6 — Never fabricate external sources

Dataset URLs, papers and documentation links must be verified.

If not verified:

```text
SOURCE NOT VERIFIED
```

---

## Rule 7 — Preserve reproducibility

Every experiment must record:

- dataset
- features
- model
- configuration
- random seed
- training date
- metrics

---

## Rule 8 — Keep MVP small

Do not add unnecessary:

- microservices
- Kubernetes
- complex cloud infrastructure
- unnecessary databases
- unnecessary AI agents
- unnecessary models

The objective is a working research prototype.

---

# 40. Recommended Agent Workflow

The project can be developed through separate agent tasks.

## Agent 1 — Research/Data

```text
Analyze the PRD and inspect the dataset.
Create DATASETS.md and implement dataset inspection.
Do not modify model code.
```

## Agent 2 — ML

```text
Implement preprocessing, sequence generation, LSTM baseline,
and training/evaluation pipeline according to PRD.md.
Run tests and report actual metrics only.
```

## Agent 3 — TFT

```text
Implement the simplified TFT architecture described in PRD.md.
First inspect existing ML abstractions and reuse them.
Do not duplicate preprocessing logic.
Add unit tests.
```

## Agent 4 — Backend

```text
Implement FastAPI inference service using the trained model interface.
Create validation schemas and tests.
```

## Agent 5 — Frontend

```text
Implement the React dashboard using the API contract.
Do not hard-code prediction results.
Display real API data.
```

Antigravity supports parallel/custom subagents and isolated workspaces, making this type of decomposition practical.

---

# 41. Final MVP

The minimum successful demonstration should be:

```text
                    DATASET
                       │
                       ▼
                 PREPROCESSING
                       │
                       ▼
                 SEQUENCE DATA
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
           LSTM                 TFT
             │                   │
             └─────────┬─────────┘
                       ▼
                  PREDICTION
                       │
                       ▼
                    FastAPI
                       │
                       ▼
                    React
                       │
                       ▼
                  DASHBOARD
```

The evaluator should be able to:

1. Select a model.
2. Select a forecast horizon.
3. Provide/choose historical glucose data.
4. Generate a prediction.
5. View predicted vs historical glucose.
6. View model metrics.
7. Compare LSTM and TFT.

---

# 42. Success Definition

The project succeeds if the team demonstrates:

### Research

A clear relationship between the research paper and implemented system.

### ML

A working LSTM baseline and simplified TFT.

### Evaluation

A fair comparison using real experimental results.

### Robustness

Evidence that the system has been tested against realistic data-quality problems.

### Software

A functioning FastAPI + React application.

### Reproducibility

Another developer can follow the documentation and reproduce the main experiment.

### Engineering

The project runs locally using documented commands and Docker.

---

# 43. Final Project Principle

The project should prioritize:

> **Correctness → Reproducibility → Research validity → Working ML pipeline → Working application → Advanced features**

Do not sacrifice a working, validated baseline for unnecessary complexity.

The final system should demonstrate that the team can take a research idea, build a reproducible ML experiment, compare models fairly, expose the model through an API, and integrate it into a usable software system.
