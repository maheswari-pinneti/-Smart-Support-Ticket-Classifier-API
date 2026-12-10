"""Shared FastAPI router for single and batch support ticket prediction."""

from __future__ import annotations

import io
import logging
from typing import Any

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import settings
from app.logging_config import log_event
from model.predict import (
    REVIEW_THRESHOLD,
    ModelArtifactsNotFoundError,
    predict_ticket_category,
)
from utils.review_queue import enqueue_review_item

router = APIRouter(tags=["Prediction"])


class FeatureContribution(BaseModel):
    """Single token/feature contribution toward the predicted class."""

    token: str
    importance: float


class PredictRequest(BaseModel):
    """Request payload for predicting a support ticket category."""

    text: str = Field(
        ...,
        description="Raw support ticket text (subject and/or description).",
        examples=["Unable to log in after SSO certificate update, getting 401 error."],
    )
    ticket_id: str | None = Field(
        default=None,
        description="Optional ticket identifier used if queued for human review.",
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional ticket metadata (e.g., product, priority, customer).",
    )


class PredictResponse(BaseModel):
    """Explainable prediction response with confidence, review flag, and top features."""

    prediction: str
    predicted_label: str
    category: str
    confidence: float | None = None
    review_required: bool
    manual_review: bool
    review_threshold: float = REVIEW_THRESHOLD
    confidence_threshold: float = REVIEW_THRESHOLD
    top_features: list[FeatureContribution] = Field(default_factory=list)
    explanation: str
    scores: dict[str, float] = Field(default_factory=dict)
    cleaned_text: str
    model_version: str | None = None
    queued_for_review: bool = False
    review_ticket_id: str | None = None


class BatchPredictionItem(BaseModel):
    """Single row outcome inside a batch CSV prediction response."""

    row_index: int
    ticket_id: str
    status: str
    predicted_label: str | None = None
    confidence: float | None = None
    review_required: bool | None = None
    queued_for_review: bool = False
    top_features: list[FeatureContribution] = Field(default_factory=list)
    error: str | None = None


class BatchPredictResponse(BaseModel):
    """Response payload for CSV batch ticket classification."""

    status: str
    total_rows: int
    processed_count: int
    error_count: int
    queued_for_review_count: int
    model_version: str | None = None
    results: list[BatchPredictionItem]


def _validate_optional_ticket_id(ticket_id: str | None) -> str | None:
    if ticket_id is None:
        return None
    stripped = ticket_id.strip()
    if not stripped:
        raise HTTPException(
            status_code=400,
            detail="ticket_id cannot be blank or whitespace-only when provided.",
        )
    return stripped


@router.post("/predict", response_model=PredictResponse)
def predict_ticket(payload: PredictRequest) -> PredictResponse:
    """Predict the category for a raw support ticket text."""
    clean_ticket_id = _validate_optional_ticket_id(payload.ticket_id)

    try:
        result = predict_ticket_category(
            payload.text,
            confidence_threshold=settings.review_threshold,
            top_k=settings.top_k_features,
        )
    except ValueError as exc:
        log_event(
            "/predict",
            "prediction",
            "validation_error",
            level=logging.WARNING,
            ticket_id=clean_ticket_id,
            detail=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactsNotFoundError as exc:
        log_event(
            "/predict",
            "prediction",
            "artifact_error",
            level=logging.ERROR,
            ticket_id=clean_ticket_id,
            detail=str(exc),
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    queued_for_review = False
    review_ticket_id: str | None = None
    if result.get("review_required"):
        item, _ = enqueue_review_item(
            text=payload.text,
            predicted_category=result["predicted_label"],
            confidence=result.get("confidence"),
            source="prediction",
            ticket_id=clean_ticket_id,
            model_version=result.get("model_version"),
        )
        queued_for_review = True
        review_ticket_id = item["ticket_id"]
        log_event(
            "/predict",
            "review_queued",
            "queued",
            ticket_id=review_ticket_id,
            predicted_label=result.get("predicted_label"),
            confidence=result.get("confidence"),
            model_version=result.get("model_version"),
        )

    log_event(
        "/predict",
        "prediction",
        "success",
        ticket_id=clean_ticket_id or review_ticket_id,
        predicted_label=result.get("predicted_label"),
        confidence=result.get("confidence"),
        review_required=result.get("review_required"),
        model_version=result.get("model_version"),
    )

    return PredictResponse(
        **result,
        queued_for_review=queued_for_review,
        review_ticket_id=review_ticket_id,
    )


@router.post("/predict-batch", response_model=BatchPredictResponse)
async def predict_tickets_batch(
    file: UploadFile = File(..., description="CSV file containing 'text' or 'issue_text' column."),
) -> BatchPredictResponse:
    """Classify a batch of support tickets uploaded as a CSV file."""
    raw_bytes = await file.read()
    if not raw_bytes or not raw_bytes.strip():
        log_event(
            "/predict-batch",
            "batch_prediction",
            "validation_error",
            level=logging.WARNING,
            filename=file.filename,
            detail="Uploaded CSV file is empty.",
        )
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        decoded = raw_bytes.decode("utf-8-sig")
        df = pd.read_csv(io.StringIO(decoded), dtype=str).fillna("")
    except UnicodeDecodeError as exc:
        log_event(
            "/predict-batch",
            "batch_prediction",
            "validation_error",
            level=logging.WARNING,
            filename=file.filename,
            detail=f"Invalid UTF-8 CSV encoding: {exc}",
        )
        raise HTTPException(
            status_code=400,
            detail="Malformed CSV upload: file must be UTF-8 encoded.",
        ) from exc
    except Exception as exc:
        log_event(
            "/predict-batch",
            "batch_prediction",
            "validation_error",
            level=logging.WARNING,
            filename=file.filename,
            detail=f"Malformed CSV upload: {exc}",
        )
        raise HTTPException(
            status_code=400, detail=f"Malformed CSV upload: {exc}"
        ) from exc

    text_col = next(
        (col for col in ("text", "issue_text") if col in df.columns),
        None,
    )
    if text_col is None:
        raise HTTPException(
            status_code=400,
            detail="Malformed CSV upload: CSV must include a 'text' or 'issue_text' column.",
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV contains no ticket rows to classify.",
        )

    results: list[BatchPredictionItem] = []
    processed_count = 0
    error_count = 0
    queued_count = 0
    model_version: str | None = None

    for idx, row in df.iterrows():
        row_num = int(idx) + 1
        raw_tid = str(row.get("ticket_id", "")).strip() if "ticket_id" in df.columns else ""
        ticket_id = raw_tid or f"BATCH-{row_num:04d}"
        text_val = str(row[text_col])

        try:
            pred = predict_ticket_category(
                text_val,
                confidence_threshold=settings.review_threshold,
                top_k=settings.top_k_features,
            )
        except ModelArtifactsNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            error_count += 1
            results.append(
                BatchPredictionItem(
                    row_index=row_num,
                    ticket_id=ticket_id,
                    status="error",
                    error=str(exc),
                )
            )
            continue

        model_version = pred.get("model_version") or model_version
        queued = False
        if pred.get("review_required"):
            enqueue_review_item(
                text=text_val,
                predicted_category=pred["predicted_label"],
                confidence=pred.get("confidence"),
                source="prediction",
                ticket_id=ticket_id,
                model_version=pred.get("model_version"),
            )
            queued = True
            queued_count += 1

        processed_count += 1
        results.append(
            BatchPredictionItem(
                row_index=row_num,
                ticket_id=ticket_id,
                status="ok",
                predicted_label=pred["predicted_label"],
                confidence=pred.get("confidence"),
                review_required=pred.get("review_required"),
                queued_for_review=queued,
                top_features=[
                    FeatureContribution(**feat)
                    for feat in pred.get("top_features", [])
                ],
            )
        )

    log_event(
        "/predict-batch",
        "batch_prediction",
        "success",
        filename=file.filename,
        total_rows=len(df),
        processed_count=processed_count,
        error_count=error_count,
        queued_for_review_count=queued_count,
        model_version=model_version,
    )

    return BatchPredictResponse(
        status="completed",
        total_rows=len(df),
        processed_count=processed_count,
        error_count=error_count,
        queued_for_review_count=queued_count,
        model_version=model_version,
        results=results,
    )
