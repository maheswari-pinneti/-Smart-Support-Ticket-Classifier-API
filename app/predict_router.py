"""Shared FastAPI router for support ticket category prediction."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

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


@router.post("/predict", response_model=PredictResponse)
def predict_ticket(payload: PredictRequest) -> PredictResponse:
    """Predict the category for a raw support ticket text."""
    try:
        result = predict_ticket_category(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactsNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    queued_for_review = False
    review_ticket_id: str | None = None
    if result.get("review_required"):
        item, _ = enqueue_review_item(
            text=payload.text,
            predicted_category=result["predicted_label"],
            confidence=result.get("confidence"),
            source="prediction",
            ticket_id=payload.ticket_id,
            model_version=result.get("model_version"),
        )
        queued_for_review = True
        review_ticket_id = item["ticket_id"]

    return PredictResponse(
        **result,
        queued_for_review=queued_for_review,
        review_ticket_id=review_ticket_id,
    )
