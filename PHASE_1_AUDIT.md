# GlucoPredict AI — Phase 1: Project Recovery and Environment Audit

**Audit Date:** 2026-12-02  
**Repository:** `https://github.com/srinivas12-lgtm/glucose-prediction`  
**Branch / Commit:** `master` @ `069ad8d` (`Initial commit`, up to date with `origin/master`)

---

## 1. Executive Summary

GlucoPredict AI is currently in an early scaffolding state with comprehensive planning documents (`PRD.md`, `ARCHITECTURE.md`, `DESIGN.md`), raw CGM datasets stored locally (`data/raw/Shanghai_T1DM` and `data/raw/Shanghai_T2DM`), and staged skeleton code for the backend API, database ORM, dataset adapter/inspection script, and React frontend.

However, **none of the ML pipeline, preprocessing, training, evaluation, testing, or YAML configuration files are implemented**, the local Python environment has **none of the `requirements.txt` packages installed**, the React TypeScript build (`npm.cmd run build`) **fails with TypeScript errors**, and `docker compose` **cannot build the frontend container** because `frontend/Dockerfile` does not exist.

During Phase 1 recovery, `.gitignore`, `.env.example`, and inaccurate completion checkboxes in `PRD.md` and `DESIGN.md` were updated to match actual repository status.

---

## 2. Git State & Repository Structure

### 2.1 Git Status (Before Phase 1 Edits)

- **Branch:** `master` (tracking `origin/master`, commit `069ad8d Initial commit`)
- **Pre-existing staged (uncommitted) changes:**
  - Modified: `api/main.py`, `api/routes/health.py`, `api/routes/models.py`, `api/routes/prediction.py`, `database/models.py`, `frontend/src/App.tsx`, `frontend/src/index.css`
  - Added: `frontend/package-lock.json`, `notebooks/inspect_dataset.py`, `src/data/adapters/shanghai_t2dm.py`

### 2.2 Phase 1 Recovery Changes Applied

- Updated `.gitignore` (added `!.env.example`, credential/secret patterns, OS junk files, Excel/Parquet/SQLite DB files, model checkpoint extensions, and training log directories).
- Populated `.env.example` (previously 0 bytes) with documented environment variables.
- Corrected completion checkboxes in `PRD.md` (Sections 6 and 36) and `DESIGN.md` (Sections 42–45).
- Created `PHASE_1_AUDIT.md` (this report).

### 2.3 Actual Repository Tree (Excluding `.git/` and `frontend/node_modules/`)

```text
glucose prediction/
├── .env.example                     (populated in Phase 1; was 0 bytes)
├── .gitignore                       (updated in Phase 1)
├── ARCHITECTURE.md                  (24,553 bytes — complete)
├── DATASETS.md                      (0 bytes — empty)
├── DESIGN.md                        (26,773 bytes — checkboxes corrected)
├── Dockerfile                       (281 bytes)
├── PHASE_1_AUDIT.md                 (created in Phase 1)
├── PRD.md                           (28,913 bytes — checkboxes corrected)
├── README.md                        (0 bytes — empty)
├── TECH_STACK.md                    (0 bytes — empty)
├── docker-compose.yml               (732 bytes)
├── requirements.txt                 (247 bytes)
├── api/
│   ├── main.py                      (627 bytes — staged)
│   ├── routes/
│   │   ├── health.py                (122 bytes — staged)
│   │   ├── models.py                (307 bytes — staged)
│   │   └── prediction.py            (1,216 bytes — staged, mock logic)
│   ├── schemas/                     (empty directory)
│   └── services/                    (empty directory)
├── configs/
│   ├── data.yaml                    (0 bytes — empty)
│   ├── lstm.yaml                    (0 bytes — empty)
│   └── tft.yaml                     (0 bytes — empty)
├── data/
│   ├── interim/                     (empty directory)
│   ├── processed/                   (empty directory)
│   └── raw/
│       ├── Shanghai_T1DM/           (17 files: .xls, .xlsx, .DS_Store; gitignored)
│       └── Shanghai_T2DM/           (109 files: .xls, .xlsx; gitignored)
├── database/
│   ├── models.py                    (1,004 bytes — staged, partial ORM)
│   └── schema.sql                   (0 bytes — empty)
├── frontend/
│   ├── .gitignore
│   ├── .oxlintrc.json
│   ├── README.md                    (default Vite template README)
│   ├── index.html                   (title still "frontend")
│   ├── package-lock.json            (staged)
│   ├── package.json
│   ├── tsconfig.app.json
│   ├── tsconfig.json
│   ├── tsconfig.node.json
│   ├── vite.config.ts
│   ├── public/                      (default Vite assets)
│   └── src/
│       ├── App.css                  (2,891 bytes — unused Vite template CSS)
│       ├── App.tsx                  (1,878 bytes — staged, mock UI, TS errors)
│       ├── index.css                (2,924 bytes — staged dashboard CSS)
│       ├── main.tsx
│       └── assets/                  (default Vite assets)
├── models/
│   ├── lstm/                        (empty directory)
│   └── tft/                         (empty directory)
├── notebooks/
│   ├── 01_eda.ipynb                 (0 bytes — empty)
│   ├── 02_data_validation.ipynb     (0 bytes — empty)
│   └── inspect_dataset.py           (939 bytes — staged)
├── src/
│   ├── data/
│   │   ├── loader.py                (0 bytes — empty)
│   │   ├── validator.py             (0 bytes — empty)
│   │   └── adapters/
│   │       └── shanghai_t2dm.py     (821 bytes — staged stub)
│   ├── datasets/
│   │   └── sequence.py              (0 bytes — empty)
│   ├── evaluation/
│   │   ├── evaluate.py              (0 bytes — empty)
│   │   └── metrics.py               (0 bytes — empty)
│   ├── features/
│   │   └── engineer.py              (0 bytes — empty)
│   ├── inference/
│   │   └── predictor.py             (0 bytes — empty)
│   ├── models/
│   │   ├── lstm/                    (empty directory)
│   │   └── tft/                     (empty directory)
│   ├── preprocessing/
│   │   ├── cleaner.py               (0 bytes — empty)
│   │   ├── missing_values.py        (0 bytes — empty)
│   │   └── scaler.py                (0 bytes — empty)
│   └── training/
│       ├── train_lstm.py            (0 bytes — empty)
│       └── train_tft.py             (0 bytes — empty)
└── tests/
    ├── api/                         (empty directory)
    ├── integration/                 (empty directory)
    └── unit/                        (empty directory)
```

---

## 3. Comparison Against Specification (`PRD.md`, `ARCHITECTURE.md`, `DESIGN.md`)

### 3.1 Existing Completed / Partial Work

| Component | File(s) | Status & Details |
|---|---|---|
| Core Planning Docs | `PRD.md`, `ARCHITECTURE.md`, `DESIGN.md` | Substantial specifications present. Completion checkboxes in `PRD.md` and `DESIGN.md` were all falsely marked `[x]` prior to Phase 1 correction. |
| FastAPI Skeleton | `api/main.py`, `api/routes/health.py`, `api/routes/models.py`, `api/routes/prediction.py` | Basic FastAPI app with CORS (`allow_origins=["*"]`), `GET /`, `GET /health`, `GET /model-info`, and `POST /predict`. Uses **mock linear trend calculation** (`last_val + trend * 0.1`), hard-codes minimum 12 observations and `model_version="v1.0"`, has unused `Depends` import, and does not load models or write to DB. |
| Database ORM | `database/models.py` | Defines `MLModel` (`models`) and `Prediction` (`predictions`) SQLAlchemy models defaulting to `sqlite:///./dev.db`. Missing `Evaluation` model (`DESIGN.md` §30), contains unused `postgresql.UUID` import, and executes `Base.metadata.create_all(bind=engine)` at import time (which fails on import if PostgreSQL is unreachable). |
| Dataset Inspection & Adapter Stub | `notebooks/inspect_dataset.py`, `src/data/adapters/shanghai_t2dm.py` | `inspect_dataset.py` inspects the first `.xls*` file in `../data/raw/Shanghai_T2DM`. `ShanghaiT2DMAdapter` only implements `glob` file discovery; `load()`, `validate()`, and `normalize()` are `pass` stubs with TODO comments. |
| Frontend Scaffold | `frontend/package.json`, `frontend/src/App.tsx`, `frontend/src/index.css` | Vite + React 19 + TypeScript 6 scaffold with mock UI (`setTimeout` health check, `Math.random()` prediction). |
| Container Definition (API) | `Dockerfile`, `docker-compose.yml` | Backend `Dockerfile` (`python:3.10-slim`) and `docker-compose.yml` (`db`, `api`, `frontend` services) exist, though incomplete (see Section 7). |

### 3.2 Empty (0-Byte) and Incomplete Files

- **Empty Documentation (0 bytes):** `README.md`, `DATASETS.md`, `TECH_STACK.md`
- **Empty Configs (0 bytes):** `configs/data.yaml`, `configs/lstm.yaml`, `configs/tft.yaml`
- **Empty Database Schema (0 bytes):** `database/schema.sql`
- **Empty Notebooks (0 bytes):** `notebooks/01_eda.ipynb`, `notebooks/02_data_validation.ipynb`
- **Empty ML / Pipeline Modules (0 bytes):**
  - `src/data/loader.py`, `src/data/validator.py`
  - `src/preprocessing/cleaner.py`, `src/preprocessing/missing_values.py`, `src/preprocessing/scaler.py`
  - `src/features/engineer.py`
  - `src/datasets/sequence.py`
  - `src/training/train_lstm.py`, `src/training/train_tft.py`
  - `src/evaluation/metrics.py`, `src/evaluation/evaluate.py`
  - `src/inference/predictor.py`
- **Incomplete / Broken Code Files:**
  - `src/data/adapters/shanghai_t2dm.py`: all methods are `pass` stubs.
  - `api/routes/prediction.py`: mock math instead of inference pipeline; `model` and `horizon_minutes` are not validated against supported values (`lstm`/`tft`, `30`/`60`).
  - `frontend/src/App.tsx`: fails `tsc -b` (`React` and `setGlucose` unused), uses mock timers instead of API calls, lacks medical disclaimer (`PRD.md` §3, §36), lacks charting library, lacks Model Comparison and Data Quality views, references `.status.offline` CSS class which is undefined in `index.css`, and leaves unused Vite starter CSS in `App.css`.

### 3.3 Missing Components & Specification Inconsistencies

1. **Missing directories/files required by `DESIGN.md` & `PRD.md`:**
   - `frontend/Dockerfile` (required by `docker-compose.yml`).
   - `.dockerignore` (without it, `COPY . .` in `Dockerfile` copies `data/raw/` and `frontend/node_modules/` into the build context).
   - `src/data/adapters/base.py` and `src/data/adapters/diatrend.py` (no `__init__.py` files exist across `src/` or `api/` either, though Python 3 namespace packages work).
   - `src/models/lstm/` and `src/models/tft/` model definitions (empty directories).
   - `src/training/train.py` (referenced in `PRD.md` §16 CLI examples `python -m src.training.train --model lstm|tft`; only empty `train_lstm.py` and `train_tft.py` exist).
   - `api/schemas/` (`prediction.py`, `model.py`) and `api/services/` (`inference.py`, `preprocessing.py`, `model_loader.py`) — directories are empty.
   - `frontend/src/components/`, `frontend/src/pages/`, `frontend/src/services/api.ts`, `frontend/src/types/prediction.ts` — none exist, and no charting library is installed in `frontend/package.json`.
   - `tests/unit/`, `tests/integration/`, `tests/api/` — zero test files exist.
   - `MODEL_TRAINING.md`, `data/README.md`, and `.gitkeep` placeholders (`data/raw/.gitkeep`, `data/interim/.gitkeep`, `data/processed/.gitkeep`, `models/lstm/.gitkeep`, `models/tft/.gitkeep`).
2. **API Contract & Schema Inconsistencies (`PRD.md` vs `DESIGN.md` vs `api/`):**
   - `GET /model-info`: `DESIGN.md` §28 specifies `{"model": "tft", "version": "1.0.0", "horizons": [30, 60]}`, whereas `api/routes/models.py` returns `{"active_models": [{"id": "tft-v1", "name": "TFT", "horizon_minutes": [30, 60]}, ...]}`.
   - `POST /predict` response: `PRD.md` §15 and `api/routes/prediction.py` use `predicted_glucose`, whereas `DESIGN.md` §28 uses `prediction`.
   - Error responses: `DESIGN.md` §29 requires `{"error": {"code": "...", "message": "..."}}`, whereas `api/routes/prediction.py` uses FastAPI's default `HTTPException(detail=...)`.
   - Database schema: `PRD.md` §24 lists 7 suggested tables; `DESIGN.md` §30 specifies `models`, `predictions`, `evaluations`; `database/models.py` only defines `models` and `predictions` (with `prediction_value` instead of `prediction`).
3. **Dataset Notes (Observed Files Only):**
   - `data/raw/Shanghai_T1DM/` (17 files) and `data/raw/Shanghai_T2DM/` (109 files) are both present locally in `.xls` and `.xlsx` formats, while `notebooks/inspect_dataset.py` and `src/data/adapters/` only reference `Shanghai_T2DM`. Actual dataset columns have **not** been inspected yet because `pandas`/`openpyxl`/`xlrd` are not installed in the Python environment.

---

## 4. Environment & Tooling Audit

Verified via terminal commands on 2026-12-02:

| Tool | Command Run | Observed Result |
|---|---|---|
| Python | `python --version` | `Python 3.11.0` (`C:\Users\srini\AppData\Local\Programs\Python\Python311\python.exe`; `py -0p` reports no launcher-registered Pythons) |
| pip | `pip --version` | `pip 22.3` |
| Virtual Environment | Workspace directory check | None found (`.venv/` or `venv/` not present) |
| Node.js | `node --version` | `v24.19.0` |
| npm | `npm.cmd --version` | `11.17.0` (`npm` via PowerShell is blocked by execution policy for `npm.ps1`; `npm.cmd` works) |
| Docker CLI | `docker --version` | `Docker version 29.6.2, build dfc4efb` |
| Docker Compose | `docker-compose.exe -f docker-compose.yml config` | Validated with exit code `0` (warns that `version: '3.8'` is obsolete; `docker compose` subcommand failed in sandbox due to `C:\Users\srini\.docker\config.json: Access is denied`) |

### Installed Python Packages (`pip list`)

Only base Jupyter/IPython runtime packages (`ipykernel 7.3.0`, `ipython 9.17.1`, `jupyter_client 8.10.0`, `jupyter_core 5.9.1`, `debugpy 1.8.22`, `tornado 6.5.10`, etc.) are installed. **None** of the packages in `requirements.txt` are installed.

Backend import check:
```text
$ python -c "import api.main"
ModuleNotFoundError: No module named 'fastapi'
(exit code 1)
```

---

## 5. Dependency Issues (`requirements.txt` & `frontend/package.json`)

### 5.1 Python (`requirements.txt`)

Current `requirements.txt` contents:
`fastapi>=0.103.1`, `uvicorn[standard]>=0.23.2`, `pydantic>=2.3.0`, `pandas>=2.1.0`, `numpy>=1.25.2`, `scikit-learn>=1.3.0`, `torch>=2.0.1`, `pytorch-lightning>=2.0.8`, `pytorch-forecasting>=1.0.0`, `psycopg2-binary>=2.9.7`, `sqlalchemy>=2.0.20`, `matplotlib>=3.7.2`, `jupyter>=1.0.0`.

**Identified Issues:**
1. **Missing Excel engines (`openpyxl`, `xlrd`):** Raw datasets in `data/raw/Shanghai_T1DM` and `data/raw/Shanghai_T2DM` contain both `.xlsx` and legacy `.xls` files. `notebooks/inspect_dataset.py` calls `pd.read_excel()`, which requires `openpyxl` (`.xlsx`) and `xlrd>=2.0.1` (`.xls`).
2. **Missing YAML parser (`pyyaml`):** Required to read `configs/data.yaml`, `configs/lstm.yaml`, and `configs/tft.yaml`.
3. **Missing `.env` loader (`python-dotenv`):** Needed for local Python runs outside Docker Compose to load `.env`.
4. **Missing test/HTTP client dependencies (`pytest`, `httpx`):** Required for `tests/unit`, `tests/integration`, and FastAPI `TestClient` in `tests/api`.
5. **Unbounded lower-bound pins (`>=`):** `pytorch-forecasting>=1.0.0`, `pytorch-lightning>=2.0.8`, `torch>=2.0.1`, and `numpy>=1.25.2` have no upper bounds; `numpy>=2.0` and newer `lightning`/`pytorch-lightning` releases frequently cause breaking incompatibilities with `pytorch-forecasting`.
6. **Python version mismatch:** Local host runs Python `3.11.0`, whereas `Dockerfile` uses `python:3.10-slim`. Aligning both on Python `3.11` (or `3.10`) avoids environment drift.

### 5.2 Frontend (`frontend/package.json`)

- Uses React `^19.2.8`, Vite `^8.3.0`, TypeScript `~6.0.2`, Oxlint `^1.81.0`.
- **No charting library** (e.g., `recharts` or `chart.js`) is installed yet, though `PRD.md` §23 and `App.tsx` (`{/* Placeholder for actual Recharts or Chart.js */}`) expect one.
- **No frontend test runner** (`vitest`, `@testing-library/react`) is installed yet (`ARCHITECTURE.md` §27, `DESIGN.md` §38).

---

## 6. Frontend Build & Runtime Verification

| Check | Command | Result |
|---|---|---|
| TypeScript + Vite Build | `cd frontend && npm.cmd run build` (`tsc -b && vite build`) | **FAILED** (exit code `2`):<br>`src/App.tsx(1,8): error TS6133: 'React' is declared but its value is never read.`<br>`src/App.tsx(6,19): error TS6133: 'setGlucose' is declared but its value is never read.` |
| Vite Bundler Only | `cd frontend && .\node_modules\.bin\vite.cmd build` | **PASSED** (built 17 modules into `dist/` in `864ms`, exit code `0`). |
| Linter | `cd frontend && npm.cmd run lint` (`oxlint`) | **PASSED with warning** (exit code `0`, `1 warning and 0 errors`: `'setGlucose' is declared but never used`). |
| Dev Server (in sandbox) | `.\node_modules\.bin\vite.cmd --port 5173 --host 127.0.0.1` | **FAILED in sandbox** with `EPERM: operation not permitted, rmdir '...\frontend\node_modules\.vite\deps'` (and `npx`/`npm.ps1` blocked in PowerShell by default execution policy unless using `npm.cmd`). |

---

## 7. Docker & Compose Audit

### 7.1 `Dockerfile`
- Uses `FROM python:3.10-slim` (differs from local Python `3.11.0`).
- `COPY . .` runs without a `.dockerignore`, which will copy `data/raw/`, `frontend/node_modules/`, `.git/`, and any `.env` or `dev.db` into the Docker build context/image.
- Installs full ML training stack (`torch`, `pytorch-lightning`, `pytorch-forecasting`, `jupyter`, `matplotlib`) into the API runtime container.
- Does not create a non-root user or define a `HEALTHCHECK`.

### 7.2 `docker-compose.yml`
- **Critical blocker:** `frontend` service specifies `build: context: ./frontend`, but **`frontend/Dockerfile` does not exist** — `docker compose up --build` will fail immediately.
- **Obsolete `version: '3.8'` key:** Triggers deprecation warning in `docker-compose.exe config`.
- **Hard-coded DB credentials:** `POSTGRES_USER: user`, `POSTGRES_PASSWORD: password`, `POSTGRES_DB: glucopredict`, and `DATABASE_URL` are hard-coded instead of reading from `.env` / environment variables.
- **`api` depends_on `db` without healthcheck:** `condition: service_started` does not wait for PostgreSQL readiness, so `database/models.py`'s import-time `Base.metadata.create_all(bind=engine)` can race and crash the API on first startup.
- **Frontend API URL not wired:** `frontend` service does not pass `VITE_API_BASE_URL` (e.g., `http://localhost:8000`) via `environment`.

---

## 8. Security & Git Hygiene Audit

1. **Raw datasets not committed (verified):** `git ls-files data models .env .env.example` returned empty. All 126 files in `data/raw/Shanghai_T1DM` and `data/raw/Shanghai_T2DM` are local-only and ignored by `.gitignore`.
2. **`.gitignore` gap fixed in Phase 1:**
   - Previously, line 3 (`.env.*`) ignored `.env.example`, preventing the example template from being committed. Fixed with `!.env.example`.
   - Previously lacked rules for local SQLite databases (`dev.db` from `database/models.py`), `.DS_Store` at root/data subdirs, standalone model checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.h5`, `*.pkl`, `*.joblib`, `*.onnx`), raw data files (`*.xls`, `*.xlsx`, `*.parquet`), and credential files (`*.pem`, `*.key`, `credentials.json`, `*secret*`). All added in Phase 1.
3. **`.env.example` fixed in Phase 1:** Was 0 bytes; populated with non-secret placeholder variables matching `PRD.md`, `DESIGN.md`, `database/models.py`, and `docker-compose.yml`.
4. **Hard-coded secrets / CORS:**
   - `docker-compose.yml` contains literal `user` / `password` defaults.
   - `api/main.py` sets `allow_origins=["*"]` with `allow_credentials=True` (invalid/insecure CORS combination in browsers; should be restricted via `CORS_ORIGINS`).
5. **Pre-existing uncommitted work:** 10 files are staged in the Git index from prior work and have not been committed yet.

---

## 9. Recommended Corrections (Prioritized for Next Phases)

1. **Commit or review staged baseline + Phase 1 recovery files** (`git status`) after Phase 1 review.
2. **Set up local Python 3.11 virtual environment** (`.venv`) and update `requirements.txt` to include `openpyxl`, `xlrd>=2.0.1`, `pyyaml`, `python-dotenv`, `pytest`, `httpx`, and compatible version bounds for `numpy`, `torch`, `pytorch-lightning`, and `pytorch-forecasting`.
3. **Fix `frontend/src/App.tsx` TypeScript errors** (`React` unused import, `setGlucose` unused state setter) and clean up unused `App.css` / missing `.status.offline` class when frontend work begins.
4. **Add `.dockerignore` and `frontend/Dockerfile`**, remove `version: '3.8'` from `docker-compose.yml`, add a Postgres `pg_isready` healthcheck, and parameterize credentials via `.env`.
5. **Remove import-time `Base.metadata.create_all(bind=engine)`** from `database/models.py` (move to FastAPI startup/lifespan or explicit migration/init) and add the `Evaluation` table.
6. **Align API contract** between `PRD.md`, `DESIGN.md`, and `api/` (`GET /model-info`, `POST /predict` field names, structured error responses).
7. **Proceed to Phase 2 (Dataset Inspection & Data Pipeline)** using `notebooks/inspect_dataset.py` against actual `Shanghai_T1DM` / `Shanghai_T2DM` files once dependencies are installed — without assuming any schema columns beforehand.

---

## 10. Exact Commands to Prepare & Run the Project

> **Note:** On this Windows machine, use `npm.cmd` in PowerShell (because `npm.ps1` is blocked by execution policy), and create a Python `.venv` before running backend/ML commands.

### 10.1 Environment Setup (Python + Environment File)

```powershell
# 1. Create and activate Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies (after adding openpyxl, xlrd, pyyaml, pytest, etc. to requirements.txt)
pip install -r requirements.txt

# 3. Create local .env from template
Copy-Item .env.example .env
```

### 10.2 Dataset Inspection (Once `pandas`, `openpyxl`, `xlrd` Are Installed)

```powershell
Set-Location notebooks
python inspect_dataset.py
```

### 10.3 Backend (Once Python Dependencies Are Installed)

```powershell
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 10.4 Frontend

```powershell
Set-Location frontend
npm.cmd install
npm.cmd run dev          # Starts Vite dev server on http://localhost:5173
npm.cmd run lint         # Runs oxlint
npm.cmd run build        # Runs tsc -b && vite build (currently fails until App.tsx TS6133 errors are fixed)
```

### 10.5 Docker Compose (After `frontend/Dockerfile` Is Added)

```powershell
docker compose up --build
```
