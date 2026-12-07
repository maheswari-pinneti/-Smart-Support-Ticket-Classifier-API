"""Verification tests and sample demo script for Day 3 ML prediction API.

Run with pytest:
    pytest test_predict.py -v

Or run directly to print sample predictions:
    python test_predict.py
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from model import predict as predict_module

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_REQUESTS_PATH = BASE_DIR / "sample_requests.json"

client = TestClient(app)


def test_predict_valid_sample_tickets() -> None:
    """Verify POST /predict returns a predicted category and scores for sample tickets."""
    samples = json.loads(SAMPLE_REQUESTS_PATH.read_text(encoding="utf-8"))
    assert len(samples) >= 3

    for item in samples:
        response = client.post("/predict", json={"text": item["text"]})
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body["category"], str) and body["category"] != ""
        assert body["confidence"] is not None
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["scores"], dict) and len(body["scores"]) > 0
        assert body["cleaned_text"] != ""


def test_predict_empty_text_returns_400() -> None:
    """Verify blank or punctuation-only ticket text returns HTTP 400."""
    for bad_text in ("", "   ", "!!! ???"):
        response = client.post("/predict", json={"text": bad_text})
        assert response.status_code == 400
        assert "detail" in response.json()


def test_predict_missing_field_and_malformed_json() -> None:
    """Verify missing required JSON fields and malformed JSON return HTTP 422."""
    missing_field_resp = client.post("/predict", json={"wrong_key": "hello"})
    assert missing_field_resp.status_code == 422

    malformed_resp = client.post(
        "/predict",
        content="{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert malformed_resp.status_code == 422


def test_predict_missing_model_artifacts_returns_503(tmp_path: Path, monkeypatch) -> None:
    """Verify missing model artifacts are handled gracefully with HTTP 503."""
    predict_module.clear_artifact_cache()
    monkeypatch.setattr(predict_module, "MODEL_PATH", tmp_path / "missing_model.pkl")
    monkeypatch.setattr(
        predict_module, "VECTORIZER_PATH", tmp_path / "missing_vectorizer.pkl"
    )
    monkeypatch.setattr(
        predict_module.predict_ticket_category,
        "__defaults__",
        (tmp_path / "missing_model.pkl", tmp_path / "missing_vectorizer.pkl"),
    )

    try:
        response = client.post(
            "/predict", json={"text": "Unable to access cloud dashboard"}
        )
        assert response.status_code == 503
        assert "Model artifacts not found" in response.json()["detail"]
    finally:
        predict_module.clear_artifact_cache()


def run_demo() -> None:
    """Send sample requests to POST /predict and print formatted results."""
    samples = json.loads(SAMPLE_REQUESTS_PATH.read_text(encoding="utf-8"))
    print("=== VJ Assist AI - Sample Predictions ===")
    for item in samples:
        response = client.post("/predict", json={"text": item["text"]})
        print(f"\n[{item['label']}]")
        print(f"Input   : {item['text']}")
        print(f"Status  : {response.status_code}")
        print(f"Response: {response.json()}")


if __name__ == "__main__":
    run_demo()
