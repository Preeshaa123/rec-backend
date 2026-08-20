# REC Causal ML Backend

This project is a FastAPI backend for a hackathon analytics workflow that combines HCP engagement data, baseline prescribing trends, propensity-score matching, and causal-outcome estimation to evaluate the impact of an event or speaker program.

The implementation is intentionally grounded in the current repository: it reads raw bronze data, builds HCP-level features, trains a propensity-score model, matches treated and control HCPs, estimates treatment effects, and exposes the generated analytical artifacts through a REST API.

## Project purpose

The backend serves as the analytics and serving layer for a causal impact dashboard. It:

- ingests the bronze CSV datasets under the project `data/bronze` directory
- prepares a clean HCP analysis frame
- trains a binary propensity model for event attendance
- matches treated HCPs to comparable controls
- estimates the ATT and confidence interval for the program effect
- writes validated outputs into `data/gold`
- exposes summary metrics and artifact access through FastAPI endpoints

## Backend architecture

The app is organized as follows:

- `app/main.py` defines the FastAPI application and the health endpoint
- `app/api/routes_ml.py` contains the ML REST endpoints
- `app/api/routes_data.py` contains dataset/report helper endpoints
- `app/services/causal_service.py` runs the end-to-end causal pipeline and writes outputs to `data/gold`
- `app/services/artifact_service.py` loads the generated JSON/CSV artifacts for API responses
- `app/ml/` contains the real ML logic:
  - `data_loader.py` loads bronze data and builds the treatment/outcome frame
  - `preprocessing.py` prepares model features
  - `propensity.py` trains the XGBoost propensity model and computes evaluation metrics
  - `matching.py` implements nearest-neighbor propensity matching and SMD balance diagnostics
  - `outcome.py` estimates ATT and outcome effects for matched cohorts

## High-level causal ML pipeline

Raw HCP data
        ↓
Preprocessing
        ↓
Propensity Score Model
        ↓
Matching
        ↓
Outcome Model
        ↓
Causal Effect / ATT
        ↓
Heterogeneous Effects
        ↓
Generated Artifacts
        ↓
FastAPI REST API
        ↓
Frontend Dashboard

## Directory structure

```text
rec-backend/
├── app/
│   ├── api/
│   │   ├── routes_data.py
│   │   └── routes_ml.py
│   ├── core/
│   ├── ml/
│   │   ├── data_loader.py
│   │   ├── matching.py
│   │   ├── outcome.py
│   │   ├── preprocessing.py
│   │   └── propensity.py
│   ├── services/
│   │   ├── artifact_service.py
│   │   └── causal_service.py
│   ├── __init__.py
│   └── main.py
├── data/
│   ├── bronze/
│   └── gold/
│       ├── causal_effect_report.json
│       ├── propensity_model_report.json
│       ├── matched_cohort.csv
│       ├── heterogeneous_effects.csv
│       └── ...
├── tests/
│   ├── test_api.py
│   └── test_causal_pipeline.py
├── .gitignore
├── README.md
├── requirements.txt
├── run_causal_pipeline.py
├── validate_pipeline.py
└── ...
```

## Canonical gold artifact directory

The repository uses the project-relative artifact directory:

```text
data/gold
```

This is resolved dynamically from the project root in the application code and is not replaced with a machine-specific hard-coded path.

## Clone the repository

```powershell
git clone <GITHUB_REPOSITORY_URL>
cd rec-backend
```

## Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## Install dependencies

```powershell
pip install -r requirements.txt
```

## Start the backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The app exposes the API at:

```text
http://127.0.0.1:8000
```

## API endpoints

The backend currently exposes the following endpoints.

### Health

- `GET /api/v1/health`
  - Returns application health status

### ML summary and reports

- `GET /api/v1/ml/summary`
  - Returns the summary metrics from the generated causal report: treatment HCP count, control HCP count, matched HCP count, matched pair count, propensity AUC, Brier score, ATT, and ATT CI
- `GET /api/v1/ml/causal-effect`
  - Returns the full causal effect JSON report
- `GET /api/v1/ml/top-factors`
  - Returns the highest-impact attendance factors from the propensity model
- `GET /api/v1/ml/heterogeneous-effects`
  - Returns a paginated list of CATE / heterogeneous effect records
- `GET /api/v1/ml/balance`
  - Returns balance diagnostics and covariate-level SMD summaries
- `GET /api/v1/ml/hcp/{hcp_id}`
  - Returns the propensity-score row for a specific HCP and whether the HCP is part of a matched pair
- `POST /api/v1/ml/run`
  - Runs the existing causal pipeline and regenerates the artifact files under `data/gold`

### Supporting data endpoint

- `GET /api/v1/dataset-summary`
  - Returns a data-profile summary for the bronze input tables

## How the frontend connects to the backend

The frontend should use the backend base URL:

```text
http://127.0.0.1:8000
```

Example:

```text
http://127.0.0.1:8000/api/v1/ml/summary
http://127.0.0.1:8000/api/v1/ml/causal-effect
http://127.0.0.1:8000/api/v1/ml/top-factors
```

The backend is purposely designed to serve downstream dashboards and lightweight UI dashboards without altering the underlying causal methodology.

## Run tests

This project uses `unittest` in the existing test suite.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

## Verify the API locally

After starting the server:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ml/summary
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ml/causal-effect
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ml/top-factors
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ml/heterogeneous-effects
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ml/balance
```

To inspect a real HCP record:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ml/hcp/<hcp_id>
```

Use a valid HCP ID from the generated `data/gold/propensity_scores.csv` file.

## Notes

- The project preserves the generated ML artifacts in `data/gold` because the API reads from that directory at runtime.
- The implementation does not rewrite the ML methodology; it uses the repository’s existing propensity scoring, matching, and outcome estimation logic.
- Secrets, virtual environments, caches, and local machine metadata are excluded from source control using the repository `.gitignore`.
