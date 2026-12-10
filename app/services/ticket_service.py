"""Unified service layer combining Day 1-6 ticket triage helpers.

Exposes clean, reusable functions for model loading, text preprocessing,
prediction, confidence scoring, keyword explanation, review queue routing,
feedback logging, model info inspection, and controlled retraining.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import settings
from model.predict import (
    ModelArtifactsNotFoundError,
    clear_artifact_cache,
    get_prediction_explanation,
    load_artifacts,
    predict_ticket_category,
)
from preprocess import clean_text
from utils.feedback import append_feedback
from utils.model_registry import (
    get_active_model_entry,
    load_model_registry,
    resolve_repo_path,
)
from utils.retrain import retrain_from_approved_feedback
from utils.review_queue import enqueue_review_item

SUPPORTED_RETRAIN_MODELS: tuple[str, ...] = (
    "multinomial_nb",
    "logistic_regression",
)


def load_model_artifacts(force_reload: bool = False) -> tuple[Any, Any]:
    """Load and cache the active model and vectorizer artifacts."""
    return load_artifacts(force_reload=force_reload)


def preprocess_ticket_text(text: str) -> str:
    """Clean and normalize raw support ticket text using the Day 2 pipeline."""
    return clean_text(text)


def compute_confidence(scores: dict[str, float]) -> float | None:
    """Return the maximum class probability from a score dictionary."""
    if not scores:
        return None
    return round(float(max(scores.values())), 4)


def generate_explanation_keywords(
    text: str, top_k: int | None = None
) -> dict[str, Any]:
    """Return predicted label and top contributing keywords for a ticket."""
    k = settings.top_k_features if top_k is None else top_k
    return get_prediction_explanation(text=text, top_k=k)


def predict_ticket(
    text: str,
    confidence_threshold: float | None = None,
    top_k_features: int | None = None,
) -> dict[str, Any]:
    """Run preprocessing, classification, confidence check, and explanation."""
    threshold = (
        settings.review_threshold
        if confidence_threshold is None
        else confidence_threshold
    )
    top_k = settings.top_k_features if top_k_features is None else top_k_features
    return predict_ticket_category(
        text=text,
        confidence_threshold=threshold,
        top_k=top_k,
    )


def enqueue_low_confidence_ticket(
    text: str,
    predicted_category: str,
    confidence: float | None,
    ticket_id: str | None = None,
    model_version: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Push a low-confidence prediction to the local review queue."""
    return enqueue_review_item(
        text=text,
        predicted_category=predicted_category,
        confidence=confidence,
        source="prediction",
        ticket_id=ticket_id,
        model_version=model_version,
    )


def record_feedback(
    ticket_text: str,
    predicted_label: str,
    confidence: float,
    corrected_label: str | None = None,
    reviewer_notes: str | None = None,
    ticket_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist reviewer feedback with timestamp and ticket ID."""
    return append_feedback(
        ticket_text=ticket_text,
        predicted_label=predicted_label,
        confidence=confidence,
        corrected_label=corrected_label,
        reviewer_notes=reviewer_notes,
        ticket_id=ticket_id,
        metadata=metadata,
    )


def trigger_retraining(
    model_key: str = "multinomial_nb",
    auto_activate: bool = False,
    allow_empty_feedback: bool = False,
) -> dict[str, Any]:
    """Trigger controlled retraining after validating the requested algorithm."""
    normalized_key = model_key.strip().lower()
    if normalized_key not in SUPPORTED_RETRAIN_MODELS:
        raise ValueError(
            f"Unsupported model_key '{model_key}'. "
            f"Supported options: {', '.join(SUPPORTED_RETRAIN_MODELS)}"
        )
    return retrain_from_approved_feedback(
        model_key=normalized_key,
        auto_activate=auto_activate,
        allow_empty_feedback=allow_empty_feedback,
    )


def check_artifacts_available(
    registry_path: Path | None = None,
) -> tuple[bool, str | None, Path | None]:
    """Check whether the active model artifact exists on disk."""
    reg_path = registry_path or settings.model_registry_json
    try:
        entry = get_active_model_entry(registry_path=reg_path)
    except Exception:
        return False, None, None

    version_id = str(entry.get("version_id")) if entry.get("version_id") else None
    artifact_raw = entry.get("artifact_path")
    if not artifact_raw:
        return False, version_id, None

    artifact_path = resolve_repo_path(artifact_raw)
    vec_raw = entry.get("vectorizer_path")
    if vec_raw:
        vec_path = resolve_repo_path(vec_raw)
        available = artifact_path.exists() and vec_path.exists()
    else:
        available = artifact_path.exists()
    return available, version_id, artifact_path


def get_model_info(registry_path: Path | None = None) -> dict[str, Any]:
    """Return active model metadata, threshold, and version registry summary."""
    reg_path = registry_path or settings.model_registry_json
    registry = load_model_registry(registry_path=reg_path)
    active_entry = get_active_model_entry(registry_path=reg_path)
    available, version_id, artifact_path = check_artifacts_available(
        registry_path=reg_path
    )
    return {
        "active_version": version_id or registry.get("active_version"),
        "artifacts_available": available,
        "artifact_path": active_entry.get("artifact_path"),
        "resolved_artifact_path": str(artifact_path) if artifact_path else None,
        "algorithm": active_entry.get("algorithm"),
        "training_time": active_entry.get("training_time"),
        "dataset_version": active_entry.get("dataset_version"),
        "dataset_rows": active_entry.get("dataset_rows"),
        "approved_feedback_used": active_entry.get("approved_feedback_used", 0),
        "metrics_summary": active_entry.get("metrics_summary", {}),
        "review_threshold": settings.review_threshold,
        "total_versions": len(registry.get("versions", [])),
    }


__all__ = [
    "ModelArtifactsNotFoundError",
    "SUPPORTED_RETRAIN_MODELS",
    "check_artifacts_available",
    "clear_artifact_cache",
    "compute_confidence",
    "enqueue_low_confidence_ticket",
    "generate_explanation_keywords",
    "get_model_info",
    "load_model_artifacts",
    "predict_ticket",
    "preprocess_ticket_text",
    "record_feedback",
    "trigger_retraining",
]
