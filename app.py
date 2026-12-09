"""
VJ Assist AI - Day 2: Ticket Preprocessing Preview API
======================================================

How to Run:
-----------
1. Execute the preprocessing pipeline first to generate data/processed_tickets.csv:
       python preprocess.py

2. Start the FastAPI server:
       python app.py
   (Runs Uvicorn on http://127.0.0.1:8000 — note: running `python app.py` directly
   avoids module name collision with the Day 1 `app/` package directory.)

3. Preview the first 10 cleaned support tickets:
       GET http://127.0.0.1:8000/tickets/preview
   Interactive docs:
       http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException

from app.models_router import router as models_router
from app.predict_router import router as predict_router
from app.review_router import router as review_router

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
PREVIEW_LIMIT = 10

app = FastAPI(
    title="VJ Assist AI - Day 3 Ticket Classifier API",
    description=(
        "Preprocess support tickets and predict ticket categories "
        "for Vijay Software Solutions Pvt Ltd."
    ),
    version="0.3.0",
)
app.include_router(predict_router)
app.include_router(review_router)
app.include_router(models_router)


def load_processed_tickets(
    csv_path: Path = PROCESSED_DATA_PATH,
    limit: int = PREVIEW_LIMIT,
) -> list[dict[str, Any]]:
    """Load up to ``limit`` cleaned ticket records from the processed CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{csv_path}'. "
            "Run 'python preprocess.py' first."
        )

    df = pd.read_csv(csv_path, keep_default_na=False)
    preview_df = df.head(limit).copy()

    if "text_length" in preview_df.columns:
        preview_df["text_length"] = preview_df["text_length"].astype(int)
    if "word_count" in preview_df.columns:
        preview_df["word_count"] = preview_df["word_count"].astype(int)
    if "has_urgent_words" in preview_df.columns:
        preview_df["has_urgent_words"] = (
            preview_df["has_urgent_words"]
            .astype(str)
            .str.lower()
            .isin({"true", "1", "yes"})
        )

    return preview_df.to_dict(orient="records")


@app.get("/", tags=["Root"])
def read_root() -> dict[str, str]:
    """Return service overview and available endpoints."""
    return {
        "service": "VJ Assist AI - Day 3 Ticket Classifier API",
        "preview_endpoint": "/tickets/preview",
        "predict_endpoint": "/predict",
        "docs": "/docs",
    }


@app.get("/tickets/preview", tags=["Tickets"])
def preview_cleaned_tickets() -> list[dict[str, Any]]:
    """Return the first 10 cleaned and feature-engineered ticket records."""
    try:
        return load_processed_tickets(PROCESSED_DATA_PATH, limit=PREVIEW_LIMIT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
