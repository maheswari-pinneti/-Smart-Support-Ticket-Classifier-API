"""Verification tests for Day 5: Explainable Inference, Feedback Logging, and Dashboard."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import review_router
from app.main import app
from model.predict import REVIEW_THRESHOLD, get_prediction_explanation
from utils import feedback as feedback_utils

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_REQUESTS_PATH = BASE_DIR / "sample_requests.json"

client = TestClient(app)


def test_predict_returns_explainable_fields_for_sample_tickets() -> None:
    """Verify POST /predict returns prediction, confidence, review_required, and top_features."""
    samples = json.loads(SAMPLE_REQUESTS_PATH.read_text(encoding="utf-8"))
    assert len(samples) >= 5

    for item in samples:
        response = client.post("/predict", json={"text": item["text"]})
        assert response.status_code == 200
        body = response.json()

        assert body["prediction"] == body["predicted_label"]
        assert isinstance(body["predicted_label"], str) and body["predicted_label"] != ""
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["review_required"], bool)
        assert body["review_required"] is (body["confidence"] < REVIEW_THRESHOLD)
        assert isinstance(body["top_features"], list)
        assert 1 <= len(body["top_features"]) <= 5
        for feat in body["top_features"]:
            assert isinstance(feat["token"], str) and feat["token"] != ""
            assert isinstance(feat["importance"], float)
        assert isinstance(body["explanation"], str) and body["explanation"] != ""


def test_short_ambiguous_ticket_sets_review_required_true() -> None:
    """Verify a short/ambiguous ticket triggers review_required=True."""
    response = client.post("/predict", json={"text": "help please"})
    assert response.status_code == 200
    body = response.json()
    assert body["confidence"] < REVIEW_THRESHOLD
    assert body["review_required"] is True


def test_get_prediction_explanation_utility() -> None:
    """Verify get_prediction_explanation extracts top contributing tokens."""
    explanation = get_prediction_explanation(
        "SSO login failed after SAML certificate update, users getting 401 unauthorized error."
    )
    assert isinstance(explanation["predicted_label"], str)
    assert 3 <= len(explanation["top_features"]) <= 5


def test_analysis_summary_endpoint() -> None:
    """Verify GET /analysis/summary returns validation metrics and error breakdown."""
    response = client.get("/analysis/summary")
    assert response.status_code == 200
    body = response.json()

    assert body["total_samples"] > 0
    assert 0.0 <= body["overall_accuracy"] <= 1.0
    assert body["review_threshold"] == REVIEW_THRESHOLD
    assert isinstance(body["per_class_performance"], dict)
    assert len(body["per_class_performance"]) > 0
    assert isinstance(body["top_confusion_pairs"], list)
    assert isinstance(body["low_confidence_cases"], list)
    assert isinstance(body["sample_misclassifications"], list)


def test_dashboard_works_when_feedback_file_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify GET /dashboard renders cleanly when no feedback has been logged yet."""
    empty_log = tmp_path / "feedback_log.csv"
    monkeypatch.setattr(feedback_utils, "FEEDBACK_LOG_PATH", empty_log)
    monkeypatch.setattr(review_router, "FEEDBACK_LOG_PATH", empty_log)
    monkeypatch.setattr(
        review_router,
        "load_recent_feedback",
        lambda limit=20: feedback_utils.load_recent_feedback(limit=limit, log_path=empty_log),
    )

    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    html_text = response.text
    assert "Total Validation Samples" in html_text
    assert "Class-Wise Performance" in html_text
    assert "Low-Confidence Cases" in html_text
    assert "Sample Misclassifications" in html_text
    assert "No reviewer feedback logged yet" in html_text


def test_feedback_logging_and_dashboard_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify POST /feedback stores records in CSV and /dashboard displays them."""
    test_log = tmp_path / "feedback_log.csv"
    monkeypatch.setattr(feedback_utils, "FEEDBACK_LOG_PATH", test_log)
    monkeypatch.setattr(review_router, "FEEDBACK_LOG_PATH", test_log)
    monkeypatch.setattr(
        review_router,
        "append_feedback",
        lambda **kwargs: feedback_utils.append_feedback(**kwargs, log_path=test_log),
    )
    monkeypatch.setattr(
        review_router,
        "load_recent_feedback",
        lambda limit=20: feedback_utils.load_recent_feedback(limit=limit, log_path=test_log),
    )

    entries = [
        {
            "ticket_text": "VPN token expired for remote engineer",
            "predicted_label": "network",
            "confidence": 0.42,
            "corrected_label": "access",
            "reviewer_notes": "VPN access token belongs to access category",
        },
        {
            "ticket_text": "Monthly payroll slip PDF missing tax deduction",
            "predicted_label": "payroll",
            "confidence": 0.81,
        },
        {
            "ticket_text": "Need laptop charger replacement",
            "predicted_label": "hardware",
            "confidence": 0.55,
            "corrected_label": "it_support",
            "reviewer_notes": "Low confidence hardware/IT overlap",
        },
    ]

    for entry in entries:
        resp = client.post("/feedback", json=entry)
        assert resp.status_code == 201
        assert resp.json()["status"] == "logged"

    assert test_log.exists()
    with test_log.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert rows[0]["corrected_label"] == "access"
    assert rows[1]["corrected_label"] == ""

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "VPN token expired for remote engineer" in dash_resp.text
    assert "VPN access token belongs to access category" in dash_resp.text
