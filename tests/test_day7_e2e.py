"""End-to-end production-readiness tests for Day 7 VJ Assist AI API."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import logging_config, models_router, predict_router, review_router
from app.config import load_config
from app.main import app
from model import predict as predict_module
from utils import feedback as feedback_utils
from utils import model_registry, retrain, review_queue

client = TestClient(app)


@pytest.fixture()
def isolated_day7_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Isolate mutable stores, models, reports, and logs in tmp_path."""
    queue_path = tmp_path / "data" / "review_queue" / "review_queue.json"
    registry_path = tmp_path / "metadata" / "model_registry.json"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    feedback_csv = tmp_path / "data" / "feedback_log.csv"
    log_file = tmp_path / "logs" / "app.log"

    logging_config.configure_logging(log_file=log_file, level="INFO")

    monkeypatch.setattr(review_queue, "REVIEW_QUEUE_PATH", queue_path)
    monkeypatch.setattr(review_queue, "DEFAULT_FEEDBACK_LOG_PATH", feedback_csv)
    monkeypatch.setattr(feedback_utils, "FEEDBACK_LOG_PATH", feedback_csv)
    monkeypatch.setattr(review_router, "FEEDBACK_LOG_PATH", feedback_csv)
    monkeypatch.setattr(model_registry, "MODEL_REGISTRY_PATH", registry_path)
    monkeypatch.setattr(predict_module, "MODEL_REGISTRY_PATH", registry_path)
    monkeypatch.setattr(retrain, "MODELS_DIR", models_dir)
    monkeypatch.setattr(retrain, "REPORTS_DIR", reports_dir)

    monkeypatch.setattr(
        predict_router,
        "enqueue_review_item",
        lambda **kwargs: review_queue.enqueue_review_item(**kwargs, queue_path=queue_path),
    )
    monkeypatch.setattr(
        review_router,
        "append_feedback",
        lambda **kwargs: feedback_utils.append_feedback(**kwargs, log_path=feedback_csv),
    )
    monkeypatch.setattr(
        review_router,
        "load_review_queue",
        lambda **kwargs: review_queue.load_review_queue(**kwargs, queue_path=queue_path),
    )
    monkeypatch.setattr(
        review_router,
        "update_review_status",
        lambda **kwargs: review_queue.update_review_status(**kwargs, queue_path=queue_path),
    )
    monkeypatch.setattr(
        models_router,
        "load_model_registry",
        lambda: model_registry.load_model_registry(registry_path=registry_path),
    )
    monkeypatch.setattr(
        models_router,
        "activate_model_version",
        lambda version_id: model_registry.activate_model_version(
            version_id=version_id, registry_path=registry_path
        ),
    )
    monkeypatch.setattr(
        models_router,
        "retrain_from_approved_feedback",
        lambda **kwargs: retrain.retrain_from_approved_feedback(
            queue_path=queue_path,
            registry_path=registry_path,
            models_dir=models_dir,
            reports_dir=reports_dir,
            **kwargs,
        ),
    )

    predict_module.clear_artifact_cache()
    yield {
        "queue_path": queue_path,
        "registry_path": registry_path,
        "models_dir": models_dir,
        "reports_dir": reports_dir,
        "feedback_csv": feedback_csv,
        "log_file": log_file,
    }
    predict_module.clear_artifact_cache()
    logging_config.configure_logging()


def test_config_loads_and_supports_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify config.json loads and environment variables override settings."""
    cfg = load_config()
    assert 0.0 <= cfg.review_threshold <= 1.0
    assert cfg.service_name == "VJ Assist AI API"

    monkeypatch.setenv("VJ_REVIEW_THRESHOLD", "0.72")
    monkeypatch.setenv("VJ_LOG_LEVEL", "DEBUG")
    overridden = load_config()
    assert overridden.review_threshold == 0.72
    assert overridden.logging_level == "DEBUG"


def test_health_and_model_info_endpoints(isolated_day7_env: dict[str, Path]) -> None:
    """Verify GET /health and GET /model-info report status, version, and artifacts."""
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["artifacts_available"] is True
    assert health["model_version"] is not None
    assert health["total_tickets"] >= 30

    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert info["active_version"] is not None
    assert info["artifacts_available"] is True
    assert "review_threshold" in info
    assert info["total_versions"] >= 1


def test_predict_and_low_confidence_review_routing(
    isolated_day7_env: dict[str, Path],
) -> None:
    """Verify POST /predict explanation fields and low-confidence review queue routing."""
    valid_resp = client.post(
        "/predict",
        json={
            "ticket_id": "E2E-101",
            "text": "Unable to log in after SSO SAML certificate renewal, getting 401 unauthorized.",
            "metadata": {"product": "VJ Cloud Portal"},
        },
    )
    assert valid_resp.status_code == 200
    body = valid_resp.json()
    assert body["predicted_label"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["review_required"], bool)
    assert len(body["top_features"]) >= 1

    ambiguous_resp = client.post(
        "/predict",
        json={"ticket_id": "E2E-102", "text": "help please"},
    )
    assert ambiguous_resp.status_code == 200
    ambiguous = ambiguous_resp.json()
    assert ambiguous["review_required"] is True
    assert ambiguous["queued_for_review"] is True
    assert ambiguous["review_ticket_id"] == "E2E-102"

    queue_resp = client.get("/review-queue", params={"status": "pending"})
    assert queue_resp.status_code == 200
    ids = [item["ticket_id"] for item in queue_resp.json()["items"]]
    assert "E2E-102" in ids


def test_input_validation_and_friendly_errors(
    isolated_day7_env: dict[str, Path],
) -> None:
    """Verify friendly 400/404/422 errors for empty text, blank IDs, and unsupported actions."""
    assert client.post("/predict", json={"text": "   "}).status_code == 400
    assert (
        client.post(
            "/predict", json={"ticket_id": "   ", "text": "Server error 500"}
        ).status_code
        == 400
    )
    assert client.post("/predict", json={}).status_code == 422
    assert client.get("/tickets/NONEXISTENT-999").status_code == 404
    assert (
        client.post("/retrain", json={"model_key": "unsupported_algo"}).status_code
        == 400
    )


def test_predict_batch_csv_and_malformed_uploads(
    isolated_day7_env: dict[str, Path],
) -> None:
    """Verify POST /predict-batch processes valid CSVs and rejects malformed ones."""
    csv_content = (
        "ticket_id,text\n"
        "B-001,Unable to login with SSO SAML 401 unauthorized\n"
        "B-002,help please\n"
        "B-003,\n"
    )
    resp = client.post(
        "/predict-batch",
        files={"file": ("batch.csv", csv_content.encode("utf-8"), "text/csv")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_rows"] == 3
    assert data["processed_count"] == 2
    assert data["error_count"] == 1
    assert data["queued_for_review_count"] >= 1

    bad_col_resp = client.post(
        "/predict-batch",
        files={"file": ("bad.csv", b"id,subject\n1,hello\n", "text/csv")},
    )
    assert bad_col_resp.status_code == 400

    empty_resp = client.post(
        "/predict-batch",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_resp.status_code == 400


def test_feedback_persistence_and_retraining_flow(
    isolated_day7_env: dict[str, Path],
) -> None:
    """Verify POST /feedback persists ticket_id + timestamp and POST /retrain versions model."""
    fb_resp = client.post(
        "/feedback",
        json={
            "ticket_id": "E2E-FB-1",
            "ticket_text": "Duplicate GST charge on renewal invoice",
            "predicted_label": "billing",
            "confidence": 0.48,
            "corrected_label": "billing",
            "reviewer_notes": "Confirmed billing category",
        },
    )
    assert fb_resp.status_code == 201
    record = fb_resp.json()["record"]
    assert record["ticket_id"] == "E2E-FB-1"
    assert record["timestamp"]

    with isolated_day7_env["feedback_csv"].open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["ticket_id"] == "E2E-FB-1"

    # Queue and approve an item so retraining has approved feedback.
    client.post("/predict", json={"ticket_id": "E2E-RQ-1", "text": "help please"})
    approve_resp = client.post(
        "/review-queue/E2E-RQ-1/approve",
        json={"reviewer": "qa_lead", "suggested_label": "access"},
    )
    assert approve_resp.status_code == 200

    retrain_resp = client.post(
        "/retrain",
        json={"model_key": "multinomial_nb", "auto_activate": True},
    )
    assert retrain_resp.status_code == 200
    retrain_data = retrain_resp.json()
    assert retrain_data["status"] == "retrained"
    new_version = retrain_data["report"]["new_version_id"]
    assert Path(retrain_data["report"]["artifact_path"]).name.startswith("ticket_model_")

    registry = json.loads(
        isolated_day7_env["registry_path"].read_text(encoding="utf-8")
    )
    assert registry["active_version"] == new_version

    # Verify structured logs were written to logs/app.log.
    log_lines = isolated_day7_env["log_file"].read_text(encoding="utf-8").splitlines()
    assert len(log_lines) >= 3
    parsed = [json.loads(line) for line in log_lines]
    assert any(entry.get("event_type") == "feedback_logged" for entry in parsed)
    assert any(entry.get("event_type") == "retrain" for entry in parsed)
