"""FastAPI router for Day 5 feedback logging, error analysis, and dashboard."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from model.predict import ModelArtifactsNotFoundError
from utils.analysis import render_dashboard_html, run_validation_analysis
from utils.feedback import FEEDBACK_LOG_PATH, append_feedback, load_recent_feedback

router = APIRouter(tags=["Review & Analysis"])


class FeedbackRequest(BaseModel):
    """Payload for logging reviewer feedback on a ticket prediction."""

    ticket_text: str = Field(..., min_length=1, description="Original ticket text.")
    predicted_label: str = Field(
        ..., min_length=1, description="Category predicted by the model."
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence score (0.0 to 1.0)."
    )
    corrected_label: str | None = Field(
        default=None, description="Optional human-corrected category label."
    )
    reviewer_notes: str | None = Field(
        default=None, description="Optional reviewer notes or context."
    )


class FeedbackResponse(BaseModel):
    """Confirmation response after storing a feedback entry."""

    status: str
    log_path: str
    record: dict[str, Any]


@router.post("/feedback", response_model=FeedbackResponse, status_code=201)
def log_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Append a reviewer feedback record to ``data/feedback_log.csv``."""
    try:
        record = append_feedback(
            ticket_text=payload.ticket_text,
            predicted_label=payload.predicted_label,
            confidence=payload.confidence,
            corrected_label=payload.corrected_label,
            reviewer_notes=payload.reviewer_notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return FeedbackResponse(
        status="logged",
        log_path=str(FEEDBACK_LOG_PATH.relative_to(FEEDBACK_LOG_PATH.parent.parent)),
        record=record,
    )


@router.get("/analysis/summary")
def get_analysis_summary() -> dict[str, Any]:
    """Return validation accuracy, per-class metrics, misclassifications, and low-confidence cases."""
    try:
        return run_validation_analysis()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelArtifactsNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/dashboard", response_class=HTMLResponse)
def get_error_analysis_dashboard() -> HTMLResponse:
    """Render an HTML error analysis and reviewer feedback dashboard."""
    try:
        summary = run_validation_analysis()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelArtifactsNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    recent_feedback = load_recent_feedback(limit=20)
    html_content = render_dashboard_html(summary=summary, recent_feedback=recent_feedback)
    return HTMLResponse(content=html_content)
