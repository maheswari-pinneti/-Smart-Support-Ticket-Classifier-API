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

from preprocess import clean_text
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "trained_model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.pkl"
DEFAULT_CONFIDENCE_THRESHOLD = 0.60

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


def predict_ticket_category(
    text: str,
    model_path: Path | str | None = None,
    vectorizer_path: Path | str | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    """Predict the support ticket category and class probabilities for raw text."""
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

    manual_review = confidence is None or confidence < confidence_threshold

    return {
        "predicted_label": predicted_label,
        "category": predicted_label,
        "confidence": confidence,
        "manual_review": manual_review,
        "confidence_threshold": round(float(confidence_threshold), 4),
        "scores": scores,
        "cleaned_text": cleaned,
    }
