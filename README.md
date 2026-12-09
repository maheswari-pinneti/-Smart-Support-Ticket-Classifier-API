# VJ Assist AI — Smart Support Ticket Classifier API

An internal AI-powered customer support ticket triage system for **Vijay Software Solutions Pvt Ltd**.  
This repository contains the **Day 1** backend foundation built with FastAPI, pandas, and Pydantic, designed to be extended across subsequent days for preprocessing, ML classification, dashboarding, and deployment.

## Tech Stack

- **Python 3**
- **FastAPI** — Web framework and automatic OpenAPI/Swagger documentation
- **Uvicorn** — ASGI server
- **pandas** — CSV dataset loading, cleaning, and feature engineering
- **NumPy** — Derived feature computation
- **Pydantic** — Request/response schema validation

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   └── main.py                # Day 1 FastAPI app, Pydantic models, and endpoints
├── data/
│   ├── tickets.csv            # Day 1 sample support tickets (30 rows)
│   ├── raw_tickets.csv        # Day 2 raw noisy support tickets (32 rows)
│   └── processed_tickets.csv  # Day 2 cleaned & feature-engineered tickets (30 rows)
├── models/
│   └── __init__.py            # Reserved for ML models
├── utils/
│   └── __init__.py            # Reserved for shared helpers
├── app.py                     # Day 2 FastAPI app with GET /tickets/preview
├── preprocess.py              # Day 2 data ingestion & preprocessing pipeline
├── requirements.txt           # Python dependencies
└── README.md
```

## Setup & Run Locally

1. **Install dependencies** (optional if already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the FastAPI server**:
   ```bash
   uvicorn app.main:app --reload
   ```

3. **Open Swagger UI** in your browser:
   - `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Basic service info and link to `/docs` |
| `GET` | `/health` | Health check returning service status and total loaded tickets |
| `GET` | `/tickets` | Returns all support tickets from `data/tickets.csv` as JSON |
| `GET` | `/tickets/{ticket_id}` | Returns a single ticket by `ticket_id`, or `404` if not found |

### Example Responses

**`GET /health`**
```json
{
  "status": "ok",
  "message": "VJ Assist AI API is running",
  "total_tickets": 30
}
```

**`GET /tickets/TKT-1001`**
```json
{
  "ticket_id": "TKT-1001",
  "customer_name": "Aarav Sharma",
  "product": "VJ Cloud Portal",
  "issue_text": "Unable to log into the production cloud dashboard after SSO certificate renewal; getting 401 Unauthorized.",
  "priority": "Critical",
  "category": "Authentication",
  "status": "Open",
  "created_at": "2026-11-20T09:15:00Z"
}
```

**`GET /tickets/TKT-9999` (404 Not Found)**
```json
{
  "detail": "Ticket with ID 'TKT-9999' was not found."
}
```

## Dataset (`data/tickets.csv`)

Contains 30 realistic software support tickets (`TKT-1001` to `TKT-1030`) with the following columns:

- `ticket_id`
- `customer_name`
- `product`
- `issue_text`
- `priority`
- `category`
- `status`
- `created_at`

---

# Day 1: Day 1 - Build the Foundation for Smart Support Ticket Classifier API

## Solution Overview

Built the Day 1 backend foundation for **VJ Assist AI API** (Vijay Software Solutions Pvt Ltd) using **FastAPI**, **Uvicorn**, **pandas**, and **Pydantic**.

- **Project Structure:**
  - `app/main.py` — Initializes the FastAPI application (`VJ Assist AI API`), loads `data/tickets.csv` into a `pandas.DataFrame` with validation for required columns, defines `Ticket` and `HealthResponse` Pydantic models, and exposes the API endpoints.
  - `data/tickets.csv` — Contains 30 realistic software support tickets (`TKT-1001` to `TKT-1030`) with fields: `ticket_id`, `customer_name`, `product`, `issue_text`, `priority`, `category`, `status`, and `created_at`.
  - `models/` and `utils/` — Placeholder packages prepared for Day 2+ preprocessing and ML model integration.
  - `requirements.txt` & `README.md` — Dependency list and project documentation.

- **Implemented Endpoints:**
  - `GET /` — Returns basic service information and a pointer to `/docs`.
  - `GET /health` — Confirms the API is running and returns the total number of loaded tickets (`total_tickets: 30`).
  - `GET /tickets` — Returns the full list of support tickets as validated JSON.
  - `GET /tickets/{ticket_id}` — Returns a single ticket matching `ticket_id`, or `404 Not Found` with a descriptive error message if the ID does not exist.

## How to Run It

1. *(Optional)* Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the Uvicorn server from the project root:
   ```bash
   python -m uvicorn app.main:app --reload
   ```
3. Open Swagger UI in your browser:
   - `http://127.0.0.1:8000/docs`

## How It Was Tested

- **Automated endpoint verification (`FastAPI TestClient`):**
  - `GET /` → `200 OK`
  - `GET /health` → `200 OK` (`{"status": "ok", "message": "VJ Assist AI API is running", "total_tickets": 30}`)
  - `GET /tickets` → `200 OK` (returned all 30 ticket records)
  - `GET /tickets/TKT-1001` → `200 OK` (returned the matching ticket JSON)
  - `GET /tickets/TKT-9999` → `404 Not Found` (`{"detail": "Ticket with ID 'TKT-9999' was not found."}`)
  - `GET /docs` → `200 OK`
- **Browser / Swagger UI verification:**
  - Started the Uvicorn server on `http://127.0.0.1:8000` and verified the live Swagger UI (`VJ Assist AI API 0.1.0`, `/openapi.json`, and all `/`, `/health`, `/tickets`, and `/tickets/{ticket_id}` routes) in Chrome.

---

# Day 2: Build Data Ingestion and Ticket Preprocessing Pipeline

## Solution Overview

Extended the **VJ Assist AI** backend with a modular data ingestion, cleaning, and feature-engineering pipeline plus a FastAPI preview endpoint:

- **`data/raw_tickets.csv`** — 32 realistic IT support tickets (`TKT-2001` to `TKT-2032`) across `email`, `portal`, and `chat` channels, including noisy text, mixed casing, special characters, missing `priority`/`channel`/`category` values, and 2 empty-text rows.
- **`preprocess.py`** — Modular preprocessing module:
  - `load_raw_tickets()` — Loads CSV with `pandas` and validates required columns (`ticket_id`, `subject`, `description`, `priority`, `channel`, `category`).
  - `handle_missing_values()` — Drops rows where both `subject` and `description` are empty, and fills missing/invalid `priority` (`medium`), `channel` (`portal`), and `category` (`general`).
  - `clean_text()` & `add_derived_features()` — Lowercases, strips symbols and extra spaces, creates `model_text` (`subject` + `description`), and computes `text_length`, `word_count`, and `has_urgent_words` (matching `urgent`, `asap`, `down`, `error`, `failed`, `issue`).
  - `preprocess_tickets()` — Saves the cleaned dataset to `data/processed_tickets.csv` and prints a before/after row summary.
- **`data/processed_tickets.csv`** — 30 ML-ready ticket records (2 empty-text rows dropped, 13 flagged with `has_urgent_words=True`).
- **`app.py`** — FastAPI application with top-of-file run instructions and `GET /tickets/preview` returning the first 10 cleaned ticket records as JSON.

## How to Run It

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the preprocessing pipeline** to generate `data/processed_tickets.csv`:
   ```bash
   python preprocess.py
   ```
3. **Start the Day 2 FastAPI server**:
   ```bash
   python app.py
   ```
4. **Preview cleaned tickets**:
   - `http://127.0.0.1:8000/tickets/preview`
   - `http://127.0.0.1:8000/docs`

### Example `GET /tickets/preview` Record

```json
{
  "ticket_id": "TKT-2001",
  "subject": "sso login failed",
  "description": "users cannot log in to vj cloud portal after saml cert update getting 401 error asap",
  "priority": "critical",
  "channel": "email",
  "category": "authentication",
  "model_text": "sso login failed users cannot log in to vj cloud portal after saml cert update getting 401 error asap",
  "text_length": 101,
  "word_count": 19,
  "has_urgent_words": true
}
```

## How It Was Tested

- **Preprocessing pipeline (`python preprocess.py`):** Processed 32 raw rows -> dropped 2 empty-text rows -> saved 30 cleaned rows (13 urgent) to `data/processed_tickets.csv`.
- **Required-column validation:** Confirmed `load_raw_tickets()` raises `ValueError: Missing required CSV columns: subject` when a required column is missing.
- **API endpoint (`GET /tickets/preview`):** Verified `200 OK` with 10 cleaned JSON records via both `FastAPI TestClient` and the live server on `http://127.0.0.1:8000/tickets/preview`.

---

# Day 3: Baseline ML Training and Prediction API

## Solution Overview

Extended **VJ Assist AI** with a reproducible baseline machine learning training pipeline, persisted model artifacts, a modular inference module, and a `POST /predict` FastAPI endpoint:

- **`train_model.py`** — Loads `data/processed_tickets.csv`, validates text and `category` columns, splits into reproducible train/test sets (`random_state=42`, `test_size=0.25`), vectorizes text using `TfidfVectorizer`, trains a `MultinomialNB` baseline classifier, prints test accuracy and a `classification_report`, and saves artifacts to `artifacts/`.
- **`artifacts/trained_model.pkl` & `artifacts/vectorizer.pkl`** — Persisted classifier and TF-IDF vectorizer saved via `joblib`.
- **`model/predict.py`** — Modular inference module that loads and caches the saved artifacts once and exposes `predict_ticket_category(text)` returning `category`, `confidence`, `scores`, and `cleaned_text`. Raises `ValueError` for blank/punctuation-only text and `ModelArtifactsNotFoundError` when artifacts are missing.
- **`app/predict_router.py` (mounted in both `app.py` and `app/main.py`)** — Exposes `POST /predict` with Pydantic request/response validation (`PredictRequest`, `PredictResponse`) and graceful error handling:
  - `400 Bad Request` for empty/blank/punctuation-only ticket text
  - `422 Unprocessable Entity` for missing `text` field or malformed JSON
  - `503 Service Unavailable` when model artifacts are missing
- **`sample_requests.json` & `test_predict.py`** — Sample ticket payloads and automated `pytest` + CLI demo script.

## How to Run It

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
2. **Train the baseline model** and generate `artifacts/trained_model.pkl` and `artifacts/vectorizer.pkl`:
   ```bash
   python train_model.py
   ```
3. **Start the FastAPI server**:
   ```bash
   python app.py
   ```
   *(Or run `python -m uvicorn app.main:app --reload` for the Day 1+3 entrypoint.)*
4. **Test `POST /predict` with `curl`** (PowerShell / Bash):
   ```bash
   curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"text\": \"Production Kubernetes pods stuck in ImagePullBackOff\"}"
   ```
5. **Run the automated test suite or demo script**:
   ```bash
   python -m pytest test_predict.py -v
   python test_predict.py
   ```

## How It Was Tested

- **Model Training (`python train_model.py`):** Trained on 30 preprocessed tickets (22 train / 8 test), printed accuracy and classification report, and created `artifacts/trained_model.pkl` and `artifacts/vectorizer.pkl`.
- **Automated Tests (`python -m pytest test_predict.py -v`):** All 4 tests passed (`test_predict_valid_sample_tickets`, `test_predict_empty_text_returns_400`, `test_predict_missing_field_and_malformed_json`, `test_predict_missing_model_artifacts_returns_503`).
- **Live Server & Sample Demo (`python test_predict.py` / `python app.py`):** Verified `POST /predict` returns `200 OK` with predicted `category`, `confidence`, `scores`, and `cleaned_text`.

---

# Day 4: Model Evaluation, Experiment Tracking, and Confidence-Aware Predictions

## Solution Overview

Extended the **VJ Assist AI** classifier with formal evaluation, local experiment tracking, run comparison, and confidence-aware `manual_review` flagging:

- **`evaluation.py`** — Computes `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, per-class precision/recall/F1/support, and confusion matrix data, with helpers to save `reports/metrics_latest.json` and `reports/confusion_matrix.json`.
- **`train_model.py`** — Supports configurable baseline models (`--model multinomial_nb` or `--model logistic_regression`), `--threshold` (default `0.60`), and `--notes`. Automatically runs `evaluation.py` after training, updates `reports/metrics_latest.json` and `reports/confusion_matrix.json`, and appends each run to `reports/experiments.json`.
- **`compare_runs.py`** — Reads `reports/experiments.json`, sorts runs by `macro_f1` descending, and prints a comparison table identifying the best model run.
- **`model/predict.py` & `app/predict_router.py`** — Updated `POST /predict` to return `predicted_label`, `category`, `confidence`, `manual_review` (`true` when `confidence < 0.60`), `confidence_threshold`, `scores`, and `cleaned_text`.

## How to Run It

1. **Train and evaluate models** (each run logs to `reports/experiments.json`):
   ```bash
   python train_model.py --model multinomial_nb --notes "MultinomialNB baseline run"
   python train_model.py --model logistic_regression --notes "LogisticRegression comparison run"
   ```
2. **Compare logged experiments** by macro F1-score:
   ```bash
   python compare_runs.py
   ```
3. **Start the FastAPI server**:
   ```bash
   python app.py
   ```
4. **Call `POST /predict`** (example with a vague ticket triggering `manual_review: true`):
   ```bash
   curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"text\": \"Need help with something please check.\"}"
   ```
5. **Run the automated test suite**:
   ```bash
   python -m pytest test_predict.py -v
   python test_predict.py
   ```

### Sample API Request & Response Examples

**Request (`POST /predict` — Technical Ticket):**
```json
{
  "text": "Production Kubernetes pods stuck in ImagePullBackOff after latest deployment."
}
```

**Response (`200 OK`):**
```json
{
  "predicted_label": "cloud deployment",
  "category": "cloud deployment",
  "confidence": 0.1965,
  "manual_review": true,
  "confidence_threshold": 0.6,
  "scores": {
    "cloud deployment": 0.1965,
    "bug": 0.1614,
    "api integration": 0.1237
  },
  "cleaned_text": "production kubernetes pods stuck in imagepullbackoff after latest deployment"
}
```

**Request (`POST /predict` — Vague Ticket):**
```json
{
  "text": "Need help with something please check."
}
```

**Response (`200 OK` — Low Confidence Flagged for Manual Review):**
```json
{
  "predicted_label": "bug",
  "category": "bug",
  "confidence": 0.1741,
  "manual_review": true,
  "confidence_threshold": 0.6,
  "scores": {
    "bug": 0.1741,
    "api integration": 0.1319,
    "cloud deployment": 0.1315
  },
  "cleaned_text": "need help with something please check"
}
```

---

# Day 5: Explainable Inference, Error Analysis Dashboard & Feedback Logging

## Solution Overview

Extended **VJ Assist AI** from a prediction API into a reviewer-assisted system:

- **Explainable Inference (`model/predict.py`, `app/predict_router.py`):**
  - Added `get_prediction_explanation(text)` and `_extract_top_features(...)` to extract up to 5 top contributing TF-IDF tokens and importance scores for the predicted class.
  - Added `REVIEW_THRESHOLD = 0.60` and updated `POST /predict` to return `prediction`, `predicted_label`, `confidence`, `review_required`, `top_features`, and a human-readable `explanation` string.
- **Feedback Logging (`utils/feedback.py`, `app/review_router.py`):**
  - Added `POST /feedback` accepting `ticket_text`, `predicted_label`, `confidence`, optional `corrected_label`, and optional `reviewer_notes`.
  - Appends structured records with UTC timestamps to `data/feedback_log.csv`.
- **Validation Error Analysis & HTML Dashboard (`utils/analysis.py`, `app/review_router.py`):**
  - Added `run_validation_analysis()` to evaluate the saved model on the deterministic validation split, computing overall accuracy, per-class accuracy/precision/recall/F1, top confusion pairs, low-confidence cases (`< REVIEW_THRESHOLD`), and sample misclassifications.
  - Exposed `GET /analysis/summary` (JSON) and `GET /dashboard` (Jinja2-free HTML dashboard including recent feedback records).

## Running & Testing Day 5

1. **Start the FastAPI server**:
   ```bash
   python -m uvicorn app.main:app --reload
   ```
2. **Open in browser**:
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - Error Analysis Dashboard: `http://127.0.0.1:8000/dashboard`
   - Validation Summary JSON: `http://127.0.0.1:8000/analysis/summary`
3. **Run automated tests**:
   ```bash
   pytest test_predict.py test_day5.py -v
   ```

## Sample Requests

**`POST /predict`**
```json
{
  "text": "SSO login failed after SAML certificate update, users getting 401 unauthorized error."
}
```

**`POST /feedback`**
```json
{
  "ticket_text": "SSO login failed after SAML certificate update, users getting 401 unauthorized error.",
  "predicted_label": "bug",
  "confidence": 0.1584,
  "corrected_label": "authentication",
  "reviewer_notes": "Confirmed SSO certificate issue"
}
```

Feedback records are stored locally at `data/feedback_log.csv`.

---

# Day 6: Human-in-the-Loop Review Queue, Model Versioning & Controlled Retraining

## Solution Overview

Extended **VJ Assist AI** with a safe operational learning workflow before production rollout:

- **Human-in-the-Loop Review Queue (`utils/review_queue.py`, `data/review_queue/review_queue.json`):**
  - `POST /predict` automatically queues any prediction with `confidence < 0.65` (`REVIEW_THRESHOLD`) into `data/review_queue/review_queue.json` with `status="pending"`.
  - `sync_disputed_feedback()` (and `POST /review-queue/sync-feedback`) imports disputed Day 5 records from `data/feedback_log.csv` without creating duplicates.
  - Support leads can **approve**, **reject**, or **defer** queued items with reviewer name, comment, corrected `suggested_label`, and UTC `reviewed_at` timestamp.
- **Model Registry (`utils/model_registry.py`, `metadata/model_registry.json`):**
  - Tracks versioned model entries (`version_id`, `training_time`, `dataset_version`, `metrics_summary`, `artifact_path`, `is_active`) and migrates legacy `reports/metrics_latest.json` metadata into `v1`.
- **Controlled Retraining & Version Switching (`utils/retrain.py`, `app/models_router.py`):**
  - Merges `data/processed_tickets.csv` with **approved** review items that have a corrected `suggested_label`, trains a fresh artifact (`models/ticket_model_v2.joblib`) without overwriting `v1`, evaluates both old and new models on a holdout split, and writes `reports/retraining_report_<timestamp>.json`.
  - `POST /models/activate/{version_id}` switches the active model used by `POST /predict` and clears the in-memory cache.

## Day 6 API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/review-queue` | List review queue items (optional `?status=pending&source=prediction`) |
| `POST` | `/review-queue/sync-feedback` | Push disputed Day 5 feedback records into the review queue |
| `POST` | `/review-queue/{ticket_id}/approve` | Approve item with `reviewer`, `suggested_label`, and optional `review_comment` |
| `POST` | `/review-queue/{ticket_id}/reject` | Reject item with `reviewer` and optional `review_comment` |
| `POST` | `/review-queue/{ticket_id}/defer` | Defer item for later review |
| `GET` | `/models/versions` | List all registered model versions and show the active version |
| `POST` | `/models/retrain` | Retrain on base dataset + approved items, save new `.joblib` & report |
| `POST` | `/models/activate/{version_id}` | Switch active model version for inference |

## Example Day 6 API Calls

**1. List pending review items (`GET /review-queue?status=pending`)**
```bash
curl "http://127.0.0.1:8000/review-queue?status=pending"
```

**2. Approve a queued item (`POST /review-queue/{ticket_id}/approve`)**
```bash
curl -X POST "http://127.0.0.1:8000/review-queue/RQ-1001/approve" \
  -H "Content-Type: application/json" \
  -d "{\"reviewer\": \"Ananya\", \"suggested_label\": \"authentication\", \"review_comment\": \"Confirmed SSO issue\"}"
```

**3. Reject a queued item (`POST /review-queue/{ticket_id}/reject`)**
```bash
curl -X POST "http://127.0.0.1:8000/review-queue/RQ-1002/reject" \
  -H "Content-Type: application/json" \
  -d "{\"reviewer\": \"Ananya\", \"review_comment\": \"Duplicate test ticket\"}"
```

**4. Trigger controlled retraining (`POST /models/retrain`)**
```bash
curl -X POST "http://127.0.0.1:8000/models/retrain" \
  -H "Content-Type: application/json" \
  -d "{\"model_key\": \"multinomial_nb\", \"auto_activate\": false}"
```

**5. Inspect & activate model versions (`GET /models/versions`, `POST /models/activate/v2`)**
```bash
curl "http://127.0.0.1:8000/models/versions"
curl -X POST "http://127.0.0.1:8000/models/activate/v2"
```

## Running Day 6 Tests

```bash
python -m pytest test_predict.py test_day5.py test_day6.py -v
```
