# VJ Assist AI — Smart Support Ticket Classifier API

An internal AI-powered customer support ticket triage system for **Vijay Software Solutions Pvt Ltd**.  
This repository contains the **Day 1** backend foundation built with FastAPI, pandas, and Pydantic, designed to be extended across subsequent days for preprocessing, ML classification, dashboarding, and deployment.

## Tech Stack

- **Python 3**
- **FastAPI** — Web framework and automatic OpenAPI/Swagger documentation
- **Uvicorn** — ASGI server
- **pandas** — CSV dataset loading and querying
- **Pydantic** — Request/response schema validation

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   └── main.py          # FastAPI app, Pydantic models, and API endpoints
├── data/
│   └── tickets.csv      # 30 sample customer support tickets
├── models/
│   └── __init__.py      # Reserved for Day 2+ ML models
├── utils/
│   └── __init__.py      # Reserved for Day 2+ preprocessing helpers
├── requirements.txt     # Python dependencies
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
