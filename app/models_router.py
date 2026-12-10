"""FastAPI router for Day 6/7 model versioning, info, controlled retraining, and activation."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.logging_config import log_event
from app.services.ticket_service import SUPPORTED_RETRAIN_MODELS, check_artifacts_available
from model.predict import clear_artifact_cache
from utils.model_registry import (
    activate_model_version,
    get_active_model_entry,
    load_model_registry,
)
from utils.retrain import retrain_from_approved_feedback

router = APIRouter(prefix="/models", tags=["Model Versioning & Retraining"])
root_router = APIRouter(tags=["Model Versioning & Retraining"])


class RetrainRequest(BaseModel):
    """Optional configuration for controlled retraining."""

    model_key: str = Field(
        default="multinomial_nb",
        description="Classifier algorithm key ('multinomial_nb' or 'logistic_regression').",
    )
    auto_activate: bool = Field(
        default=False,
        description="If true, automatically activate the newly trained model version.",
    )
    allow_empty_feedback: bool = Field(
        default=False,
        description="If true, allow retraining on base dataset even without approved review items.",
    )


def _execute_retrain(
    payload: RetrainRequest | None,
    endpoint: str,
) -> dict[str, Any]:
    req = payload or RetrainRequest()
    normalized_key = req.model_key.strip().lower()
    if normalized_key not in SUPPORTED_RETRAIN_MODELS:
        detail = (
            f"Unsupported model_key '{req.model_key}'. "
            f"Supported options: {', '.join(SUPPORTED_RETRAIN_MODELS)}"
        )
        log_event(
            endpoint,
            "retrain",
            "validation_error",
            level=logging.WARNING,
            model_key=req.model_key,
            detail=detail,
        )
        raise HTTPException(status_code=400, detail=detail)

    try:
        report = retrain_from_approved_feedback(
            model_key=normalized_key,
            auto_activate=req.auto_activate,
            allow_empty_feedback=req.allow_empty_feedback,
        )
    except FileNotFoundError as exc:
        log_event(
            endpoint,
            "retrain",
            "not_found",
            level=logging.ERROR,
            model_key=normalized_key,
            detail=str(exc),
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        log_event(
            endpoint,
            "retrain",
            "validation_error",
            level=logging.WARNING,
            model_key=normalized_key,
            detail=str(exc),
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    log_event(
        endpoint,
        "retrain",
        "success",
        model_key=normalized_key,
        new_version_id=report.get("new_version_id"),
        auto_activated=report.get("auto_activated"),
        approved_samples_used=report.get("approved_samples_used"),
    )
    return {
        "status": "retrained",
        "report": report,
    }


@router.get("/versions")
def list_model_versions() -> dict[str, Any]:
    """List all registered model versions and indicate which version is active."""
    registry = load_model_registry()
    return {
        "active_version": registry.get("active_version"),
        "total_versions": len(registry.get("versions", [])),
        "versions": registry.get("versions", []),
    }


@router.post("/retrain")
def trigger_controlled_retrain(
    payload: RetrainRequest | None = None,
) -> dict[str, Any]:
    """Train a new versioned model artifact using base data + approved review items."""
    return _execute_retrain(payload=payload, endpoint="/models/retrain")


@root_router.post("/retrain")
def trigger_retrain_root(
    payload: RetrainRequest | None = None,
) -> dict[str, Any]:
    """Day 7 alias for controlled retraining at ``POST /retrain``."""
    return _execute_retrain(payload=payload, endpoint="/retrain")


@root_router.get("/model-info")
def get_active_model_info() -> dict[str, Any]:
    """Return active model metadata, artifact availability, and current threshold."""
    registry = load_model_registry()
    active_id = registry.get("active_version")
    versions = registry.get("versions", [])
    active_entry = next(
        (v for v in versions if v.get("version_id") == active_id),
        versions[-1] if versions else {},
    )
    available, resolved_version, artifact_path = check_artifacts_available()
    log_event(
        "/model-info",
        "model_info",
        "success",
        active_version=resolved_version or active_id,
        artifacts_available=available,
    )
    return {
        "active_version": active_id or resolved_version,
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
        "total_versions": len(versions),
    }


@router.post("/activate/{version_id}")
def activate_model(version_id: str) -> dict[str, Any]:
    """Switch the active model version used by POST /predict."""
    clean_version = version_id.strip()
    if not clean_version:
        raise HTTPException(status_code=400, detail="version_id cannot be blank.")

    try:
        entry = activate_model_version(version_id=clean_version)
    except KeyError as exc:
        log_event(
            f"/models/activate/{clean_version}",
            "model_activate",
            "not_found",
            level=logging.WARNING,
            version_id=clean_version,
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        log_event(
            f"/models/activate/{clean_version}",
            "model_activate",
            "artifact_missing",
            level=logging.ERROR,
            version_id=clean_version,
        )
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    clear_artifact_cache()
    log_event(
        f"/models/activate/{clean_version}",
        "model_activate",
        "success",
        active_version=entry["version_id"],
    )
    return {
        "status": "activated",
        "active_version": entry["version_id"],
        "model": entry,
    }
