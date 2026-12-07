"""Verification tests and sample demo script for Day 3 & Day 4 ML API.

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
from compare_runs import rank_runs_by_macro_f1
from evaluation import compute_evaluation_metrics
from model import predict as predict_module

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_REQUESTS_PATH = BASE_DIR / "sample_requests.json"

client = TestClient(app)


def test_predict_valid_sample_tickets() -> None:
    """Verify POST /predict returns predicted_label, confidence, and manual_review."""
    samples = json.loads(SAMPLE_REQUESTS_PATH.read_text(encoding="utf-8"))
    assert len(samples) >= 3

    for item in samples:
        response = client.post("/predict", json={"text": item["text"]})
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body["predicted_label"], str) and body["predicted_label"] != ""
        assert body["category"] == body["predicted_label"]
        assert body["confidence"] is not None
        assert 0.0 <= body["confidence"] <= 1.0
        assert isinstance(body["manual_review"], bool)
        assert body["manual_review"] is (
            body["confidence"] < body["confidence_threshold"]
        )
        assert isinstance(body["scores"], dict) and len(body["scores"]) > 0
        assert body["cleaned_text"] != ""


def test_predict_vague_ticket_triggers_manual_review() -> None:
    """Verify an intentionally vague ticket has low confidence and manual_review=True."""
    response = client.post(
        "/predict", json={"text": "Need help with something please check."}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["confidence"] < body["confidence_threshold"]
    assert body["manual_review"] is True


def test_predict_above_threshold_sets_manual_review_false() -> None:
    """Verify manual_review is False when confidence meets or exceeds the threshold."""
    result = predict_module.predict_ticket_category(
        "Monthly payroll CSV export throws 500 internal server error.",
        confidence_threshold=0.10,
    )
    assert result["confidence"] >= 0.10
    assert result["manual_review"] is False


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


def test_predict_missing_model_artifacts_returns_503(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify missing model artifacts are handled gracefully with HTTP 503."""
    predict_module.clear_artifact_cache()
    monkeypatch.setattr(predict_module, "MODEL_PATH", tmp_path / "missing_model.pkl")
    monkeypatch.setattr(
        predict_module, "VECTORIZER_PATH", tmp_path / "missing_vectorizer.pkl"
    )
    monkeypatch.setattr(
        predict_module.predict_ticket_category,
        "__defaults__",
        (
            tmp_path / "missing_model.pkl",
            tmp_path / "missing_vectorizer.pkl",
            predict_module.DEFAULT_CONFIDENCE_THRESHOLD,
        ),
    )

    try:
        response = client.post(
            "/predict", json={"text": "Unable to access cloud dashboard"}
        )
        assert response.status_code == 503
        assert "Model artifacts not found" in response.json()["detail"]
    finally:
        predict_module.clear_artifact_cache()


def test_evaluation_module_metrics() -> None:
    """Verify compute_evaluation_metrics computes overall, per-class, and confusion matrix."""
    y_true = ["billing", "billing", "bug", "access"]
    y_pred = ["billing", "bug", "bug", "access"]
    result = compute_evaluation_metrics(
        y_true=y_true,
        y_pred=y_pred,
        label_names=["access", "billing", "bug"],
    )
    assert result["accuracy"] == 0.75
    assert "macro_precision" in result
    assert "macro_recall" in result
    assert "macro_f1" in result
    assert result["per_class"]["access"]["support"] == 1
    assert len(result["confusion_matrix"]) == 3


def test_compare_runs_ranks_by_macro_f1() -> None:
    """Verify rank_runs_by_macro_f1 places the highest macro F1 run first."""
    runs = [
        {"run_id": "run-1", "metrics": {"macro_f1": 0.12, "accuracy": 0.25}},
        {"run_id": "run-2", "metrics": {"macro_f1": 0.45, "accuracy": 0.50}},
    ]
    ranked = rank_runs_by_macro_f1(runs)
    assert ranked[0]["run_id"] == "run-2"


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
