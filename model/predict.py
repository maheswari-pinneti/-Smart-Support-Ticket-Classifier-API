"""Inference module for VJ Assist AI - Smart Support Ticket Classifier.

Loads the persisted TF-IDF vectorizer and trained classifier once, caches them
in memory, and exposes ``predict_ticket_category(text)`` for API or script use.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np

from preprocess import clean_text

ARTIFACTS_DIR = BASE_DIR / "artifacts"
_DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "trained_model.pkl"
_DEFAULT_VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.pkl"
MODEL_PATH = _DEFAULT_MODEL_PATH
VECTORIZER_PATH = _DEFAULT_VECTORIZER_PATH
MODEL_REGISTRY_PATH = BASE_DIR / "metadata" / "model_registry.json"
REVIEW_THRESHOLD = 0.65
DEFAULT_CONFIDENCE_THRESHOLD = REVIEW_THRESHOLD
DEFAULT_TOP_K_FEATURES = 5

_CACHED_MODEL: Any | None = None
_CACHED_VECTORIZER: Any | None = None
_CACHED_VERSION_ID: str | None = None


class ModelArtifactsNotFoundError(FileNotFoundError):
    """Raised when the trained model or vectorizer artifact cannot be loaded."""


def clear_artifact_cache() -> None:
    """Reset cached model and vectorizer (useful for tests or reloading)."""
    global _CACHED_MODEL, _CACHED_VECTORIZER, _CACHED_VERSION_ID
    _CACHED_MODEL = None
    _CACHED_VECTORIZER = None
    _CACHED_VERSION_ID = None


def _resolve_active_artifact_paths() -> tuple[Path, Path | None, str | None]:
    """Resolve model and vectorizer paths from the model registry if present."""
    if MODEL_PATH != _DEFAULT_MODEL_PATH or VECTORIZER_PATH != _DEFAULT_VECTORIZER_PATH:
        return Path(MODEL_PATH), Path(VECTORIZER_PATH), None

    if MODEL_REGISTRY_PATH.exists() and MODEL_REGISTRY_PATH.stat().st_size > 0:
        from utils.model_registry import get_active_model_entry, resolve_repo_path

        entry = get_active_model_entry(registry_path=MODEL_REGISTRY_PATH)
        m_path = resolve_repo_path(entry["artifact_path"])
        vec_raw = entry.get("vectorizer_path")
        v_path = resolve_repo_path(vec_raw) if vec_raw else None
        return m_path, v_path, str(entry.get("version_id"))

    return Path(MODEL_PATH), Path(VECTORIZER_PATH), "v1"


def load_artifacts(
    model_path: Path | str | None = None,
    vectorizer_path: Path | str | None = None,
    force_reload: bool = False,
) -> tuple[Any, Any]:
    """Load and cache the trained classifier and TF-IDF vectorizer."""
    global _CACHED_MODEL, _CACHED_VECTORIZER, _CACHED_VERSION_ID

    use_registry = model_path is None and vectorizer_path is None
    if use_registry:
        m_path, v_path, active_version_id = _resolve_active_artifact_paths()
        if (
            not force_reload
            and _CACHED_MODEL is not None
            and _CACHED_VECTORIZER is not None
            and _CACHED_VERSION_ID == active_version_id
        ):
            return _CACHED_MODEL, _CACHED_VECTORIZER
    else:
        m_path = Path(MODEL_PATH if model_path is None else model_path)
        v_path = Path(VECTORIZER_PATH) if vectorizer_path is None else Path(vectorizer_path)
        active_version_id = None
        if not force_reload and _CACHED_MODEL is not None and _CACHED_VECTORIZER is not None:
            return _CACHED_MODEL, _CACHED_VECTORIZER

    if not m_path.exists():
        raise ModelArtifactsNotFoundError(
            f"Model artifacts not found: {m_path}. "
            "Run 'python train_model.py' to train and generate artifacts."
        )

    try:
        loaded_obj = joblib.load(m_path)
    except Exception as exc:
        raise ModelArtifactsNotFoundError(
            f"Failed to load model artifacts: {exc}"
        ) from exc

    if isinstance(loaded_obj, dict) and "model" in loaded_obj and "vectorizer" in loaded_obj:
        model = loaded_obj["model"]
        vectorizer = loaded_obj["vectorizer"]
        if active_version_id is None and loaded_obj.get("version_id"):
            active_version_id = str(loaded_obj["version_id"])
    else:
        if v_path is None or not v_path.exists():
            raise ModelArtifactsNotFoundError(
                f"Model artifacts not found: {v_path}. "
                "Run 'python train_model.py' to train and generate artifacts."
            )
        try:
            model = loaded_obj
            vectorizer = joblib.load(v_path)
        except Exception as exc:
            raise ModelArtifactsNotFoundError(
                f"Failed to load model artifacts: {exc}"
            ) from exc

    if use_registry:
        _CACHED_MODEL = model
        _CACHED_VECTORIZER = vectorizer
        _CACHED_VERSION_ID = active_version_id

    return model, vectorizer


def _extract_top_features(
    model: Any,
    vectorizer: Any,
    feature_vector: Any,
    predicted_label: str,
    top_k: int = DEFAULT_TOP_K_FEATURES,
) -> list[dict[str, Any]]:
    """Extract top weighted tokens from ``feature_vector`` for ``predicted_label``."""
    nonzero_indices = feature_vector.nonzero()[1]
    if len(nonzero_indices) == 0 or top_k <= 0:
        return []

    feature_names = vectorizer.get_feature_names_out()
    classes = [str(label) for label in getattr(model, "classes_", [])]
    class_idx = classes.index(predicted_label) if predicted_label in classes else 0

    weights: np.ndarray | None = None
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 2:
            if coef.shape[0] == 1 and len(classes) == 2:
                weights = coef[0] if class_idx == 1 else -coef[0]
            elif class_idx < coef.shape[0]:
                weights = coef[class_idx]
    elif hasattr(model, "feature_log_prob_"):
        log_probs = np.asarray(model.feature_log_prob_, dtype=float)
        if log_probs.ndim == 2 and class_idx < log_probs.shape[0]:
            if log_probs.shape[0] > 1:
                other_probs = np.delete(log_probs, class_idx, axis=0)
                weights = log_probs[class_idx] - np.mean(other_probs, axis=0)
            else:
                weights = log_probs[class_idx]

    contributions: list[tuple[str, float]] = []
    for idx in nonzero_indices:
        tfidf_val = float(feature_vector[0, idx])
        score = tfidf_val * float(weights[idx]) if weights is not None else tfidf_val
        contributions.append((str(feature_names[idx]), round(score, 4)))

    contributions.sort(key=lambda item: item[1], reverse=True)
    return [
        {"token": token, "importance": score}
        for token, score in contributions[:top_k]
    ]


def get_prediction_explanation(
    text: str,
    model_path: Path | str | None = None,
    vectorizer_path: Path | str | None = None,
    top_k: int = DEFAULT_TOP_K_FEATURES,
) -> dict[str, Any]:
    """Transform ``text`` and return the predicted class with top contributing tokens."""
    if not isinstance(text, str):
        raise ValueError("Ticket text must be a string.")

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError(
            "Ticket text cannot be empty or contain only punctuation/whitespace."
        )

    model, vectorizer = load_artifacts(
        model_path=model_path,
        vectorizer_path=vectorizer_path,
    )
    features = vectorizer.transform([cleaned])
    predicted_label = str(model.predict(features)[0])
    top_features = _extract_top_features(
        model=model,
        vectorizer=vectorizer,
        feature_vector=features,
        predicted_label=predicted_label,
        top_k=top_k,
    )
    return {
        "predicted_label": predicted_label,
        "top_features": top_features,
        "cleaned_text": cleaned,
    }


def _build_explanation_summary(
    predicted_label: str,
    confidence: float | None,
    top_features: list[dict[str, Any]],
    review_required: bool,
) -> str:
    """Build a human-readable explanation sentence for a ticket prediction."""
    conf_text = f"{confidence * 100:.1f}%" if confidence is not None else "unknown"
    tokens = ", ".join(item["token"] for item in top_features)
    if tokens:
        base = f"Predicted '{predicted_label}' ({conf_text} confidence) driven by keywords: {tokens}."
    else:
        base = f"Predicted '{predicted_label}' ({conf_text} confidence) with no strong vocabulary matches."
    if review_required:
        base += " Flagged for manual review due to low confidence."
    return base


def predict_ticket_category(
    text: str,
    model_path: Path | str | None = None,
    vectorizer_path: Path | str | None = None,
    confidence_threshold: float = REVIEW_THRESHOLD,
    top_k: int = DEFAULT_TOP_K_FEATURES,
) -> dict[str, Any]:
    """Predict the support ticket category, confidence, and top contributing features."""
    if not isinstance(text, str):
        raise ValueError("Ticket text must be a string.")

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError(
            "Ticket text cannot be empty or contain only punctuation/whitespace."
        )

    model, vectorizer = load_artifacts(
        model_path=model_path,
        vectorizer_path=vectorizer_path,
    )

    features = vectorizer.transform([cleaned])
    predicted_label = str(model.predict(features)[0])

    scores: dict[str, float] = {}
    confidence: float | None = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        classes = [str(label) for label in model.classes_]
        scores = {
            label: round(float(prob), 4)
            for label, prob in sorted(
                zip(classes, probabilities),
                key=lambda item: item[1],
                reverse=True,
            )
        }
        confidence = round(float(max(probabilities)), 4)

    review_required = confidence is None or confidence < confidence_threshold
    top_features = _extract_top_features(
        model=model,
        vectorizer=vectorizer,
        feature_vector=features,
        predicted_label=predicted_label,
        top_k=top_k,
    )
    explanation = _build_explanation_summary(
        predicted_label=predicted_label,
        confidence=confidence,
        top_features=top_features,
        review_required=review_required,
    )

    return {
        "prediction": predicted_label,
        "predicted_label": predicted_label,
        "category": predicted_label,
        "confidence": confidence,
        "review_required": review_required,
        "manual_review": review_required,
        "review_threshold": round(float(confidence_threshold), 4),
        "confidence_threshold": round(float(confidence_threshold), 4),
        "top_features": top_features,
        "explanation": explanation,
        "scores": scores,
        "cleaned_text": cleaned,
        "model_version": _CACHED_VERSION_ID,
    }
