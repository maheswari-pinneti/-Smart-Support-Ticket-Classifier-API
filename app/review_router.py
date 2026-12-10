"""FastAPI router for Day 5 feedback logging, error analysis, and dashboard."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.logging_config import log_event
from model.predict import ModelArtifactsNotFoundError
from utils.analysis import render_dashboard_html, run_validation_analysis
from utils.feedback import FEEDBACK_LOG_PATH, append_feedback, load_recent_feedback
from utils.review_queue import (
    load_review_queue,
    sync_disputed_feedback,
    update_review_status,
)

router = APIRouter(tags=["Review & Analysis"])


class FeedbackRequest(BaseModel):
    """Payload for logging reviewer feedback on a ticket prediction."""

    ticket_id: str | None = Field(
        default=None, description="Optional ticket identifier associated with this prediction."
    )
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
    metadata: dict[str, Any] | None = Field(
        default=None, description="Optional metadata associated with the ticket."
    )


class FeedbackResponse(BaseModel):
    """Confirmation response after storing a feedback entry."""

    status: str
    log_path: str
    record: dict[str, Any]


@router.post("/feedback", response_model=FeedbackResponse, status_code=201)
def log_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Append a reviewer feedback record to ``data/feedback_log.csv``."""
    clean_ticket_id: str | None = None
    if payload.ticket_id is not None:
        clean_ticket_id = payload.ticket_id.strip()
        if not clean_ticket_id:
            raise HTTPException(
                status_code=400,
                detail="ticket_id cannot be blank or whitespace-only when provided.",
            )

    try:
        record = append_feedback(
            ticket_text=payload.ticket_text,
            predicted_label=payload.predicted_label,
            confidence=payload.confidence,
            corrected_label=payload.corrected_label,
            reviewer_notes=payload.reviewer_notes,
            ticket_id=clean_ticket_id,
            metadata=payload.metadata,
        )
    except ValueError as exc:
        log_event(
            "/feedback",
            "feedback_logged",
            "validation_error",
            level=logging.WARNING,
            ticket_id=clean_ticket_id,
            detail=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log_event(
        "/feedback",
        "feedback_logged",
        "success",
        ticket_id=record.get("ticket_id"),
        predicted_label=record.get("predicted_label"),
        corrected_label=record.get("corrected_label") or None,
    )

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


class ReviewActionRequest(BaseModel):
    """Payload for approving, rejecting, or deferring a queued review item."""

    reviewer: str = Field(..., min_length=1, description="Name or ID of the support lead.")
    review_comment: str | None = Field(
        default=None, description="Optional reviewer notes or decision rationale."
    )


class ApproveReviewRequest(ReviewActionRequest):
    """Payload for approving a queued review item with a final corrected label."""

    suggested_label: str | None = Field(
        default=None,
        description="Final corrected category label (required if not already set on the item).",
    )


def _apply_review_action(
    ticket_id: str,
    action: str,
    reviewer: str,
    review_comment: str | None = None,
    suggested_label: str | None = None,
) -> dict[str, Any]:
    """Shared handler for approve, reject, and defer review queue endpoints."""
    clean_ticket_id = ticket_id.strip()
    if not clean_ticket_id:
        raise HTTPException(status_code=400, detail="ticket_id cannot be blank.")

    try:
        updated = update_review_status(
            ticket_id=clean_ticket_id,
            action=action,
            reviewer=reviewer,
            review_comment=review_comment,
            suggested_label=suggested_label,
        )
    except KeyError as exc:
        log_event(
            f"/review-queue/{clean_ticket_id}/{action}",
            "review_decision",
            "not_found",
            level=logging.WARNING,
            ticket_id=clean_ticket_id,
            action=action,
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        log_event(
            f"/review-queue/{clean_ticket_id}/{action}",
            "review_decision",
            "validation_error",
            level=logging.WARNING,
            ticket_id=clean_ticket_id,
            action=action,
            detail=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log_event(
        f"/review-queue/{clean_ticket_id}/{action}",
        "review_decision",
        updated["status"],
        ticket_id=clean_ticket_id,
        reviewer=reviewer,
        suggested_label=updated.get("suggested_label"),
    )
    return {"status": updated["status"], "item": updated}


@router.get("/review-queue")
def list_review_queue(
    status: str | None = Query(
        default=None,
        description="Optional filter: pending, approved, rejected, or deferred.",
    ),
    source: str | None = Query(
        default=None,
        description="Optional filter: prediction or feedback.",
    ),
) -> dict[str, Any]:
    """List items in the human-in-the-loop review queue."""
    try:
        items = load_review_queue(status=status, source=source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "total": len(items),
        "status_filter": status,
        "source_filter": source,
        "items": items,
    }


@router.post("/review-queue/sync-feedback")
def sync_feedback_to_review_queue() -> dict[str, Any]:
    """Push disputed Day 5 feedback records into the review queue."""
    summary = sync_disputed_feedback()
    return {"status": "synced", **summary}


@router.post("/review-queue/{ticket_id}/approve")
def approve_review_item(
    ticket_id: str, payload: ApproveReviewRequest
) -> dict[str, Any]:
    """Approve a queued ticket with a final corrected label."""
    return _apply_review_action(
        ticket_id=ticket_id,
        action="approve",
        reviewer=payload.reviewer,
        review_comment=payload.review_comment,
        suggested_label=payload.suggested_label,
    )


@router.post("/review-queue/{ticket_id}/reject")
def reject_review_item(
    ticket_id: str, payload: ReviewActionRequest
) -> dict[str, Any]:
    """Reject a queued ticket so it is excluded from retraining."""
    return _apply_review_action(
        ticket_id=ticket_id,
        action="reject",
        reviewer=payload.reviewer,
        review_comment=payload.review_comment,
    )


@router.post("/review-queue/{ticket_id}/defer")
def defer_review_item(
    ticket_id: str, payload: ReviewActionRequest
) -> dict[str, Any]:
    """Defer a queued ticket for later review."""
    return _apply_review_action(
        ticket_id=ticket_id,
        action="defer",
        reviewer=payload.reviewer,
        review_comment=payload.review_comment,
    )
