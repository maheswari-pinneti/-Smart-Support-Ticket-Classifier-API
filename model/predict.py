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
MODEL_PATH = ARTIFACTS_DIR / "trained_model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.pkl"
REVIEW_THRESHOLD = 0.60
DEFAULT_CONFIDENCE_THRESHOLD = REVIEW_THRESHOLD
DEFAULT_TOP_K_FEATURES = 5

_CACHED_MODEL: Any | None = None
_CACHED_VECTORIZER: Any | None = None


class ModelArtifactsNotFoundError(FileNotFoundError):
    """Raised when the trained model or vectorizer artifact cannot be loaded."""


def clear_artifact_cache() -> None:
    """Reset cached model and vectorizer (useful for tests or reloading)."""
    global _CACHED_MODEL, _CACHED_VECTORIZER
    _CACHED_MODEL = None
    _CACHED_VECTORIZER = None


def load_artifacts(
    model_path: Path | str | None = None,
    vectorizer_path: Path | str | None = None,
    force_reload: bool = False,
) -> tuple[Any, Any]:
    """Load and cache the trained classifier and TF-IDF vectorizer."""
    global _CACHED_MODEL, _CACHED_VECTORIZER

    if not force_reload and _CACHED_MODEL is not None and _CACHED_VECTORIZER is not None:
        return _CACHED_MODEL, _CACHED_VECTORIZER

    m_path = Path(MODEL_PATH if model_path is None else model_path)
    v_path = Path(VECTORIZER_PATH if vectorizer_path is None else vectorizer_path)

    missing = [str(p) for p in (m_path, v_path) if not p.exists()]
    if missing:
        raise ModelArtifactsNotFoundError(
            "Model artifacts not found: "
            + ", ".join(missing)
            + ". Run 'python train_model.py' to train and generate artifacts."
        )

    try:
        model = joblib.load(m_path)
        vectorizer = joblib.load(v_path)
    except Exception as exc:
        raise ModelArtifactsNotFoundError(
            f"Failed to load model artifacts: {exc}"
        ) from exc

    _CACHED_MODEL = model
    _CACHED_VECTORIZER = vectorizer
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
    }
