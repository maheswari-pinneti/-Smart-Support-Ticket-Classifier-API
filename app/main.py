"""VJ Assist AI API - Day 7 Production-Ready Integrated Service.

FastAPI backend for Vijay Software Solutions Pvt Ltd's internal
customer support ticket triage system.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.logging_config import configure_logging, log_event
from app.models_router import root_router as models_root_router
from app.models_router import router as models_router
from app.predict_router import router as predict_router
from app.review_router import router as review_router
from app.services.ticket_service import check_artifacts_available

configure_logging()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = settings.tickets_csv

REQUIRED_COLUMNS = {
    "ticket_id",
    "customer_name",
    "product",
    "issue_text",
    "priority",
    "category",
    "status",
    "created_at",
}


class Ticket(BaseModel):
    """Schema representing a single customer support ticket."""

    ticket_id: str = Field(..., description="Unique ticket identifier")
    customer_name: str = Field(..., description="Name of the customer")
    product: str = Field(..., description="Product or service name")
    issue_text: str = Field(..., description="Detailed description of the issue")
    priority: str = Field(..., description="Ticket priority level")
    category: str = Field(..., description="Issue category")
    status: str = Field(..., description="Current ticket status")
    created_at: str = Field(..., description="ISO-8601 creation timestamp")


class HealthResponse(BaseModel):
    """Schema for the health check response."""

    status: str
    message: str
    total_tickets: int
    model_version: str | None = None
    artifacts_available: bool = False
    review_threshold: float = settings.review_threshold


def load_tickets(csv_path: Path = DATA_FILE) -> pd.DataFrame:
    """Load support tickets from a CSV file into a pandas DataFrame."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Ticket dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {sorted(missing_cols)}")

    return df


tickets_df = load_tickets()

app = FastAPI(
    title=settings.service_name,
    description=(
        "Internal AI-powered customer support ticket triage API for "
        "Vijay Software Solutions Pvt Ltd."
    ),
    version=settings.service_version,
)
app.include_router(predict_router)
app.include_router(review_router)
app.include_router(models_router)
app.include_router(models_root_router)


@app.get("/", tags=["Root"])
def read_root() -> dict[str, str]:
    """Return basic service information."""
    return {
        "service": settings.service_name,
        "version": settings.service_version,
        "message": "Welcome to VJ Assist AI. Visit /docs for interactive API documentation.",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Confirm the service is running and report model version and artifact status."""
    artifacts_available, model_version, _ = check_artifacts_available()
    status_str = "ok" if artifacts_available else "degraded"
    log_event(
        "/health",
        "health_check",
        status_str,
        model_version=model_version,
        artifacts_available=artifacts_available,
    )
    return HealthResponse(
        status=status_str,
        message="VJ Assist AI API is running",
        total_tickets=int(len(tickets_df)),
        model_version=model_version,
        artifacts_available=artifacts_available,
        review_threshold=settings.review_threshold,
    )


@app.get("/tickets", response_model=list[Ticket], tags=["Tickets"])
def get_all_tickets() -> list[dict[str, str]]:
    """Return all support tickets from the dataset."""
    return tickets_df.to_dict(orient="records")


@app.get("/tickets/{ticket_id}", response_model=Ticket, tags=["Tickets"])
def get_ticket_by_id(ticket_id: str) -> dict[str, str]:
    """Return a single support ticket by its ticket_id."""
    clean_id = ticket_id.strip()
    if not clean_id:
        raise HTTPException(
            status_code=400,
            detail="ticket_id cannot be blank or whitespace-only.",
        )

    matched = tickets_df[tickets_df["ticket_id"] == clean_id]
    if matched.empty:
        log_event(
            f"/tickets/{clean_id}",
            "ticket_lookup",
            "not_found",
            level=logging.WARNING,
            ticket_id=clean_id,
        )
        raise HTTPException(
            status_code=404,
            detail=f"Ticket with ID '{clean_id}' was not found.",
        )
    return matched.iloc[0].to_dict()
