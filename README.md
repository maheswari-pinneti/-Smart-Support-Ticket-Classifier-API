# VJ Assist AI — Smart Support Ticket Classifier API

An internal AI-powered customer support ticket triage service for **Vijay Software Solutions Pvt Ltd**.  
Built with FastAPI, scikit-learn, pandas, and Pydantic, this Day 7 release integrates ticket ingestion, confidence-aware ML classification, keyword explainability, human-in-the-loop review queueing, feedback logging, controlled retraining, configuration management, structured logging, and automated tests.

## Tech Stack

- **Python 3**
- **FastAPI** & **Uvicorn** — REST API, Swagger UI (`/docs`), and input validation
- **scikit-learn** & **joblib** — TF-IDF vectorization, MultinomialNB / LogisticRegression classification, and versioned `.joblib` / `.pkl` artifacts
- **pandas** & **NumPy** — CSV ingestion, batch processing, and feature/metric computation
- **Pydantic** — Strict request/response schema validation
- **pytest** & **httpx** — Automated unit and end-to-end API testing

## Project Structure

```text
.
├── app/
│   ├── main.py                # FastAPI entrypoint, health, and ticket endpoints
│   ├── config.py              # config.json + VJ_* environment variable loader
│   ├── logging_config.py      # Structured JSON logging (console + logs/app.log)
│   ├── predict_router.py      # POST /predict and POST /predict-batch (CSV)
│   ├── review_router.py       # /feedback, /review-queue/*, /analysis/summary, /dashboard
│   ├── models_router.py       # /model-info, /retrain, /models/versions, /models/activate/{id}
│   └── services/
│       └── ticket_service.py  # Reusable Day 1–6 ML, queue, feedback, and retrain helpers
├── artifacts/                 # Baseline v1 model & vectorizer (.pkl)
├── models/                    # Versioned retrained model bundles (e.g. ticket_model_v2.joblib)
├── metadata/
│   └── model_registry.json    # Model version registry and active version pointer
├── data/
│   ├── tickets.csv            # Base support tickets (30 rows)
│   ├── processed_tickets.csv  # Cleaned & feature-engineered dataset
│   ├── sample_tickets.csv     # Sample CSV for POST /predict-batch demo
│   ├── sample_feedback.json   # Sample JSON payloads for POST /feedback
│   ├── feedback_log.csv       # Persisted reviewer feedback records
│   └── review_queue/
│       └── review_queue.json  # Low-confidence & disputed ticket review queue
├── logs/
│   └── app.log                # Structured JSON application logs
├── reports/
│   └── day7_release_report.md # Day 7 release readiness & test summary report
├── tests/
│   └── test_day7_e2e.py       # Day 7 end-to-end API & workflow tests
├── config.json                # Runtime configuration (thresholds, paths, log level)
├── requirements.txt           # Python dependencies
└── README.md
```

## Setup & Run Locally

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure (optional)**:
   Edit `config.json` or set environment variables without changing code:
   - `VJ_REVIEW_THRESHOLD` (default `0.65`)
   - `VJ_LOG_LEVEL` (default `INFO`)
   - `VJ_MODEL_VERSION` (default `active`)
   - `VJ_LOG_FILE` (default `logs/app.log`)

3. **Start the FastAPI server**:
   ```bash
   uvicorn app.main:app --reload
   ```

4. **Open interactive Swagger UI**:
   - `http://127.0.0.1:8000/docs`

5. **Run the automated test suite**:
   ```bash
   python -m pytest -v
   ```

## Core API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, active `model_version`, `artifacts_available`, and `review_threshold` |
| `GET` | `/model-info` | Active model metadata, algorithm, metrics summary, and version count |
| `POST` | `/predict` | Classify a single ticket with confidence, top keywords, and auto-review routing |
| `POST` | `/predict-batch` | Upload a CSV (`text` or `issue_text` column) for batch classification |
| `GET` | `/review-queue` | List human-review items (filter by `status` or `source`) |
| `POST` | `/review-queue/{ticket_id}/approve` | Approve a queued ticket with a corrected label |
| `POST` | `/review-queue/{ticket_id}/reject` | Reject a queued ticket from retraining |
| `POST` | `/review-queue/{ticket_id}/defer` | Defer a queued ticket for later review |
| `POST` | `/feedback` | Persist reviewer feedback (`ticket_id`, timestamp, corrected label, notes) |
| `POST` | `/retrain` | Trigger controlled retraining (`multinomial_nb` or `logistic_regression`) |
| `GET` | `/models/versions` | List all registered model versions |
| `POST` | `/models/activate/{version_id}` | Switch the active model version |
| `GET` | `/analysis/summary` | Validation accuracy, per-class metrics, and confusion pairs |
| `GET` | `/dashboard` | HTML error analysis and recent feedback dashboard |

## Quick Demo Commands

- **Health check**:
  ```bash
  curl http://127.0.0.1:8000/health
  ```
- **Single prediction**:
  ```bash
  curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d "{\"ticket_id\":\"DEMO-1\",\"text\":\"Unable to log in after SSO SAML cert renewal, 401 error\"}"
  ```
- **Batch CSV prediction**:
  ```bash
  curl -X POST http://127.0.0.1:8000/predict-batch -F "file=@data/sample_tickets.csv"
  ```

## Output File Locations

- **Application Logs**: `logs/app.log`
- **Review Queue**: `data/review_queue/review_queue.json`
- **Feedback Log**: `data/feedback_log.csv`
- **Model Registry**: `metadata/model_registry.json`
- **Versioned Models**: `models/ticket_model_<version>.joblib`
- **Release Report**: `reports/day7_release_report.md`
