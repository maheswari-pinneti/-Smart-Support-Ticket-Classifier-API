"""FastAPI router for Day 6 model versioning, controlled retraining, and activation."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from model.predict import clear_artifact_cache
from utils.model_registry import activate_model_version, load_model_registry
from utils.retrain import retrain_from_approved_feedback

router = APIRouter(prefix="/models", tags=["Model Versioning & Retraining"])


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
    req = payload or RetrainRequest()
    try:
        report = retrain_from_approved_feedback(
            model_key=req.model_key,
            auto_activate=req.auto_activate,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "retrained",
        "report": report,
    }


@router.post("/activate/{version_id}")
def activate_model(version_id: str) -> dict[str, Any]:
    """Switch the active model version used by POST /predict."""
    try:
        entry = activate_model_version(version_id=version_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    clear_artifact_cache()
    return {
        "status": "activated",
        "active_version": entry["version_id"],
        "model": entry,
    }
