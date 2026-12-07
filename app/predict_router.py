"""Shared FastAPI router for support ticket category prediction."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from model.predict import ModelArtifactsNotFoundError, predict_ticket_category

router = APIRouter(tags=["Prediction"])


class PredictRequest(BaseModel):
    """Request payload for predicting a support ticket category."""

    text: str = Field(
        ...,
        description="Raw support ticket text (subject and/or description).",
        examples=["Unable to log in after SSO certificate update, getting 401 error."],
    )


class PredictResponse(BaseModel):
    """Prediction response with predicted label, confidence, and manual review flag."""

    predicted_label: str
    category: str
    confidence: float | None = None
    manual_review: bool
    confidence_threshold: float = 0.60
    scores: dict[str, float] = Field(default_factory=dict)
    cleaned_text: str


@router.post("/predict", response_model=PredictResponse)
def predict_ticket(payload: PredictRequest) -> PredictResponse:
    """Predict the category for a raw support ticket text."""
    try:
        result = predict_ticket_category(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelArtifactsNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return PredictResponse(**result)
