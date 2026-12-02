# GlucoPredict AI — System Architecture

## 1. Project Overview

**GlucoPredict AI** is an AI-based blood-glucose forecasting system designed to predict future glucose levels from Continuous Glucose Monitoring (CGM) time-series data.

The system uses:

- **LSTM** as the baseline forecasting model.
- **Temporal Fusion Transformer (TFT)** as the primary forecasting model.
- **30-minute and 60-minute** forecasting horizons.
- **FastAPI** for model serving and inference.
- **React + TypeScript** for the user interface.
- **PostgreSQL** for application and prediction metadata.
- **Docker** for reproducible deployment.

The architecture is designed to support research experimentation while also providing an end-to-end application for demonstrating glucose predictions.

---

# 2. Architecture Goals

The system architecture has the following goals:

1. Build a complete end-to-end glucose forecasting pipeline.
2. Train the TFT model on the selected CGM dataset.
3. Provide an LSTM baseline for comparison.
4. Support 30-minute and 60-minute forecasting.
5. Prevent data leakage during preprocessing and training.
6. Separate ML training from production inference.
7. Provide a REST API for predictions.
8. Provide a dashboard for visualization.
9. Make the system reproducible using Docker.
10. Keep dataset-specific assumptions isolated.

---

# 3. High-Level System Architecture

```mermaid
flowchart TD

    A[CGM Research Dataset]

    A --> B[Data Ingestion]

    B --> C[Data Validation]

    C --> D[Data Preprocessing]

    D --> E[Feature Engineering]

    E --> F[Sequence Generation]

    F --> G[LSTM Baseline]

    F --> H[TFT Primary Model]

    G --> I[Model Evaluation]

    H --> I

    I --> J[Model Comparison]

    J --> K[Saved Model Artifacts]

    K --> L[FastAPI Inference API]

    L --> M[(PostgreSQL)]

    L --> N[React Dashboard]

    N --> O[Forecast Visualization]
```

---

# 4. End-to-End Architecture

The complete system consists of five major layers:

```text
┌──────────────────────────────────────────────┐
│              USER INTERFACE                  │
│          React + TypeScript                  │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│              APPLICATION LAYER               │
│                 FastAPI                      │
│          Prediction / Model APIs             │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│                MODEL LAYER                   │
│                                              │
│        ┌──────────┐       ┌──────────┐      │
│        │   LSTM   │       │   TFT    │      │
│        │ Baseline │       │ Primary  │      │
│        └──────────┘       └──────────┘      │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│              DATA / ML LAYER                 │
│                                              │
│ Validation → Preprocessing → Features        │
│                  → Sequences                 │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│                 DATASET                      │
│        CGM / Glucose Time-Series             │
└──────────────────────────────────────────────┘
```

---

# 5. Data Architecture

The data architecture converts raw research data into model-ready time-series sequences.

```mermaid
flowchart LR

    A[Raw Dataset]
    --> B[Dataset Adapter]

    B --> C[Schema Validation]

    C --> D[Data Cleaning]

    D --> E[Time Alignment]

    E --> F[Feature Engineering]

    F --> G[Processed Time Series]

    G --> H[Train Data]

    G --> I[Validation Data]

    G --> J[Test Data]

    H --> K[Model Training]
    I --> K

    J --> L[Final Evaluation]
```

---

# 6. Data Ingestion Layer

The ingestion layer is responsible for loading the selected research dataset.

Its responsibilities are:

- Read the dataset.
- Identify relevant files.
- Normalize the input representation.
- Identify patient identifiers.
- Identify timestamps.
- Identify glucose measurements.
- Identify additional available variables.
- Produce a consistent internal data representation.

Dataset-specific column names must **not** be hard-coded into the entire system.

Instead, the architecture should use a dataset adapter.

```text
Dataset
   ↓
Dataset Adapter
   ↓
Normalized Data
```

---

# 7. Data Validation Layer

The validation layer verifies whether the dataset can safely enter the ML pipeline.

```mermaid
flowchart TD

    A[Raw Data]

    A --> B{Required Fields?}

    B -->|No| C[Validation Error]
    B -->|Yes| D{Valid Timestamps?}

    D -->|No| C
    D -->|Yes| E{Valid Glucose Values?}

    E -->|No| C
    E -->|Yes| F{Duplicate Records?}

    F --> G[Duplicate Handling]

    G --> H[Missing Data Analysis]

    H --> I[Sampling Analysis]

    I --> J[Data Quality Report]
```

The architecture should validate:

- Required columns
- Timestamp validity
- Patient identifiers
- Glucose values
- Duplicate records
- Missing values
- Sampling intervals
- Patient-level data availability

---

# 8. Preprocessing Architecture

The preprocessing pipeline transforms raw time-series data into clean model-ready data.

```text
Raw Data
   ↓
Timestamp Parsing
   ↓
Sorting
   ↓
Duplicate Handling
   ↓
Invalid Value Detection
   ↓
Missing Value Handling
   ↓
Time Alignment / Resampling
   ↓
Normalization
   ↓
Processed Data
```

The same preprocessing configuration must be available during inference.

---

# 9. Feature Engineering Architecture

The feature engineering layer converts processed data into useful model inputs.

Features are conceptually divided into:

```text
Features
│
├── Target Variable
│
├── Time-Varying Observed Variables
│
├── Time-Varying Known Variables
│
└── Static Variables
```

Potential variables depend on the final dataset.

Examples may include:

- glucose
- insulin
- meals/carbohydrates
- activity
- heart rate
- time-related variables
- patient-level characteristics

The system must only use variables that are actually available in the selected dataset.

---

# 10. Sequence Generation Architecture

The forecasting models require historical sequences.

```text
Historical Window
───────────────────────────────
t-N ... t-3 ... t-2 t-1 t
                         │
                         ▼
                    Prediction
                         │
               ┌─────────┴─────────┐
               ▼                   ▼
            +30 min             +60 min
```

The lookback window must be configurable and derived from the dataset's verified sampling interval.

Phase 2 inspection of ShanghaiT1DM and ShanghaiT2DM confirmed a **nominal 15-minute** CGM sampling interval (subject to grid alignment, as isolated 17–60 minute gaps and localized sub-second jitter exist):

```text
30-minute forecast horizon = 2 nominal sampling steps
60-minute forecast horizon = 4 nominal sampling steps
```

The final lookback window length, sequence length, and gap-handling policies will be finalized in Phase 3 rather than assuming 5-minute sampling or a fixed 120-minute / 24-timestep window.

---

# 11. Data Leakage Prevention

Data leakage prevention is a core architectural requirement.

The model must never receive information that would not be available at prediction time.

The architecture therefore follows:

```text
Raw Dataset
     ↓
Split Strategy
     ↓
Training / Validation / Test
     ↓
Preprocessing
     ↓
Feature Engineering
     ↓
Sequence Generation
```

Operations that learn parameters from data, such as normalization, must be fitted using the training data and then applied to validation/test/inference data.

Future glucose values must never be used as input features.

---

# 12. ML Architecture

The project contains two forecasting models.

```mermaid
flowchart TD

    A[Processed Time-Series]

    A --> B[Sequence Generator]

    B --> C[LSTM Baseline]

    B --> D[TFT Primary Model]

    C --> E[LSTM Predictions]

    D --> F[TFT Predictions]

    E --> G[Evaluation]

    F --> G

    G --> H[Model Comparison]
```

---

# 13. LSTM Architecture

LSTM serves as the baseline model.

```text
Input Sequence
      ↓
LSTM
      ↓
Dropout
      ↓
Dense Layer
      ↓
Forecast
```

The LSTM provides a relatively simple recurrent forecasting baseline against which TFT can be evaluated.

---

# 14. TFT Architecture

The **Temporal Fusion Transformer** is the primary model.

The high-level architecture is:

```mermaid
flowchart TD

    A[Input Features]

    A --> B[Variable Selection]

    B --> C[Feature Embeddings]

    C --> D[Gated Residual Networks]

    D --> E[LSTM Encoder / Decoder]

    E --> F[Static Enrichment]

    F --> G[Multi-Head Attention]

    G --> H[Gating + Residual Connections]

    H --> I[Prediction Head]

    I --> J[30 / 60 Minute Forecast]
```

Major TFT concepts include:

- Variable Selection Networks
- Feature Embeddings
- Gated Residual Networks
- LSTM Encoder/Decoder
- Static Enrichment
- Multi-Head Attention
- Gating
- Residual Connections
- Multi-Horizon Forecasting

The implementation may use the established **PyTorch Forecasting TFT implementation** rather than manually implementing every internal component.

---

# 15. TFT Input Architecture

TFT can conceptually receive:

```text
                    TFT
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
 Static Variables   Known       Observed
                    Future       History
                   Variables     Variables
        │            │            │
        └────────────┼────────────┘
                     ▼
             Variable Selection
                     ↓
              TFT Processing
                     ↓
                Prediction
```

The exact feature groups depend on the selected dataset.

---

# 16. Forecasting Architecture

The system supports two primary forecasting horizons:

```text
Current Time
     │
     ├──────────────► 30-minute prediction
     │
     └────────────────────────► 60-minute prediction
```

The model architecture should support multi-horizon forecasting rather than creating completely independent applications for each horizon.

---

# 17. Model Training Architecture

```mermaid
flowchart LR

    A[Processed Dataset]

    A --> B[Train Split]
    A --> C[Validation Split]

    B --> D[TimeSeriesDataSet]
    C --> E[Validation DataLoader]

    D --> F[TFT / LSTM]

    F --> G[Training]

    G --> H[Validation]

    H --> I[Early Stopping]

    I --> J[Best Checkpoint]

    J --> K[Model Artifact]
```

Training artifacts should include:

```text
Model checkpoint
Configuration
Feature information
Preprocessing information
Training metadata
Evaluation metrics
```

---

# 18. Model Evaluation Architecture

```text
                    Test Dataset
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
          LSTM Model            TFT Model
              │                     │
              ▼                     ▼
        LSTM Predictions       TFT Predictions
              │                     │
              └──────────┬──────────┘
                         ▼
                    Evaluation
                         │
                ┌────────┴────────┐
                ▼                 ▼
               MAE              RMSE
                │                 │
                └────────┬────────┘
                         ▼
                  Model Comparison
```

Primary evaluation metrics:

- **MAE**
- **RMSE**

Additional metrics can be added if justified by the research objective.

---

# 19. Model Artifact Architecture

The trained models should be separated from the source code.

```text
models/
│
├── lstm/
│   ├── model checkpoint
│   ├── configuration
│   └── metadata
│
└── tft/
    ├── model checkpoint
    ├── configuration
    └── metadata
```

The inference service should load the selected model artifact rather than retraining the model.

---

# 20. Backend Architecture

FastAPI acts as the bridge between the trained ML models and the frontend.

```mermaid
flowchart LR

    A[React Dashboard]
        --> B[FastAPI]

    B --> C[Input Validation]

    C --> D[Preprocessing]

    D --> E[Model Loader]

    E --> F[TFT / LSTM]

    F --> G[Prediction]

    G --> H[Response]

    H --> A
```

Backend responsibilities:

- API request handling
- Input validation
- Preprocessing
- Model loading
- Inference
- Prediction formatting
- Error handling
- Metadata storage

---

# 21. Database Architecture

PostgreSQL stores application metadata rather than the raw research dataset.

```mermaid
erDiagram

    MODEL ||--o{ PREDICTION : produces

    MODEL ||--o{ EVALUATION : has

    MODEL {
        uuid id
        string name
        string version
        string artifact_path
    }

    PREDICTION {
        uuid id
        uuid model_id
        datetime created_at
        int horizon_minutes
        float prediction
    }

    EVALUATION {
        uuid id
        uuid model_id
        string dataset
        string metric
        float value
    }
```

The system should minimize storage of sensitive or personally identifiable information.

---

# 22. Frontend Architecture

The React application provides visualization and interaction.

```mermaid
flowchart TD

    A[React Application]

    A --> B[Dashboard]

    A --> C[Prediction View]

    A --> D[Model Comparison]

    A --> E[Data Quality]

    B --> F[Glucose Chart]

    C --> G[Forecast Chart]

    D --> H[Metric Table]

    E --> I[Quality Indicators]

    A --> J[API Client]

    J --> K[FastAPI]
```

---

# 23. Dashboard Architecture

The dashboard should provide:

```text
┌───────────────────────────────────────┐
│          Glucose Forecast             │
├───────────────────────────────────────┤
│                                       │
│  Historical Glucose                  │
│        ────────────────               │
│                    ╲                  │
│                     ╲ Predicted       │
│                      ╲──────          │
│                                       │
├───────────────────────────────────────┤
│  30 min Forecast │ 60 min Forecast   │
├───────────────────────────────────────┤
│       Model: TFT / LSTM              │
└───────────────────────────────────────┘
```

---

# 24. Application Deployment Architecture

The application uses containerized services.

```mermaid
flowchart TD

    A[User Browser]

    A --> B[React Container]

    B --> C[FastAPI Container]

    C --> D[TFT/LSTM Model]

    C --> E[PostgreSQL Container]

    F[Docker Compose]

    F --> B
    F --> C
    F --> E
```

---

# 25. Training vs Production Architecture

Training and production inference should be separated.

```text
                 TRAINING ENVIRONMENT
                        │
                        ▼
                Research Dataset
                        │
                        ▼
                 Data Pipeline
                        │
                        ▼
                TFT / LSTM Training
                        │
                        ▼
                  Model Artifact
                        │
                        │
                        ▼
                 PRODUCTION SYSTEM
                        │
                        ▼
                     FastAPI
                        │
                        ▼
                 Model Inference
                        │
                        ▼
                  React Dashboard
```

This prevents expensive model training from occurring whenever a user requests a prediction.

---

# 26. Complete System Architecture

```mermaid
flowchart TB

    subgraph DATA["DATA LAYER"]

        A[Research Dataset]

        B[Dataset Adapter]

        C[Data Validation]

        D[Preprocessing]

        E[Feature Engineering]

        A --> B
        B --> C
        C --> D
        D --> E

    end


    subgraph ML["MACHINE LEARNING LAYER"]

        F[Sequence Generation]

        G[LSTM Baseline]

        H[TFT Primary Model]

        I[Evaluation]

        E --> F

        F --> G
        F --> H

        G --> I
        H --> I

        I --> J[Model Artifacts]

    end


    subgraph BACKEND["BACKEND LAYER"]

        K[FastAPI]

        L[Inference Service]

        M[(PostgreSQL)]

        J --> K
        K --> L
        K --> M

    end


    subgraph FRONTEND["FRONTEND LAYER"]

        N[React + TypeScript]

        O[Dashboard]

        P[Forecast Visualization]

        Q[Model Comparison]

        K --> N

        N --> O
        N --> P
        N --> Q

    end
```

---

# 27. Technology Architecture

| Layer | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| ML | PyTorch |
| Forecasting | PyTorch Forecasting |
| Baseline | LSTM |
| Primary Model | TFT |
| Backend | FastAPI |
| API Validation | Pydantic |
| Frontend | React + TypeScript |
| Build Tool | Vite |
| Database | PostgreSQL |
| Development Database | SQLite-compatible option |
| Containerization | Docker |
| Orchestration | Docker Compose |
| Testing | pytest + frontend testing tools |

---

# 28. Security and Privacy Architecture

The system should follow these principles:

```text
Research Dataset
      ↓
Local/Controlled Processing
      ↓
Processed ML Data
      ↓
Model Training
      ↓
Model Artifact
      ↓
Prediction API
```

The architecture should avoid:

- committing restricted datasets to Git
- storing unnecessary patient information
- exposing database credentials
- exposing model files unnecessarily
- logging sensitive data

Secrets should be stored using environment variables.

---

# 29. Reliability Architecture

The system should fail safely.

Examples:

```text
Insufficient history
        ↓
API validation error

Invalid input
        ↓
API validation error

Missing model
        ↓
Model availability error

Invalid dataset
        ↓
Data validation error

Corrupt model artifact
        ↓
Model loading error
```

The frontend should display meaningful error messages rather than silently showing invalid predictions.

---

# 30. Reproducibility Architecture

Every experiment should be associated with:

```text
Dataset version
Model
Model configuration
Feature set
Lookback window
Forecast horizon
Random seed
Training configuration
Evaluation metrics
Model artifact
```

This allows the team to reproduce experiments and compare different configurations.

---

# 31. Architectural Principles

The project follows these principles:

### 1. Modularity

Each major component should have a clear responsibility.

### 2. Reproducibility

Training experiments must be reproducible.

### 3. Data Leakage Prevention

Future information must never enter model inputs.

### 4. Separation of Concerns

Training, inference, backend, frontend, and database responsibilities remain separate.

### 5. Configuration Over Hard-Coding

Dataset and model parameters should be configurable.

### 6. Dataset Independence

Dataset-specific assumptions should remain inside dataset adapters.

### 7. Testability

Major components should be independently testable.

### 8. Minimal Complexity

Only components required for the project's objectives should be implemented.

---

# 32. Final Architecture Decision

The project's primary ML architecture is:

```text
                 Glucose Dataset
                       │
                       ▼
              Data Processing
                       │
                       ▼
              Feature Engineering
                       │
                       ▼
              Sequence Generation
                       │
              ┌────────┴────────┐
              ▼                 ▼
           LSTM              TFT
         Baseline           Primary
              │                 │
              └────────┬────────┘
                       ▼
                  Evaluation
                       │
                       ▼
                Model Artifacts
                       │
                       ▼
                    FastAPI
                       │
                       ▼
                React Dashboard
```

The project does **not** require a pretrained Gluformer model for the MVP.

The central research model is **TFT trained on the selected glucose/CGM dataset**, with **LSTM serving as the baseline**.

---

# 33. Architecture Summary

The final system follows:

```text
DATA
 ↓
VALIDATION
 ↓
PREPROCESSING
 ↓
FEATURE ENGINEERING
 ↓
SEQUENCE GENERATION
 ↓
┌─────────────┐
│ LSTM        │ → Baseline
├─────────────┤
│ TFT         │ → Primary
└─────────────┘
 ↓
EVALUATION
 ↓
MODEL ARTIFACT
 ↓
FASTAPI
 ↓
POSTGRESQL
 ↓
REACT
 ↓
FORECAST DASHBOARD
```

The architecture is intentionally designed so that the **ML pipeline remains the core of the project**, while FastAPI, PostgreSQL, React, and Docker provide the application and deployment layers around it.