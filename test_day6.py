"""Verification tests for Day 6: Review Queue, Model Registry, and Controlled Retraining."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import models_router, predict_router, review_router
from app.main import app
from model import predict as predict_module
from utils import model_registry, retrain, review_queue

client = TestClient(app)


@pytest.fixture()
def isolated_day6_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Isolate review queue, model registry, models, and reports in tmp_path."""
    queue_path = tmp_path / "data" / "review_queue" / "review_queue.json"
    registry_path = tmp_path / "metadata" / "model_registry.json"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    feedback_csv = tmp_path / "data" / "feedback_log.csv"
    feedback_csv.parent.mkdir(parents=True, exist_ok=True)
    feedback_csv.write_text(
        "timestamp,ticket_text,predicted_label,confidence,corrected_label,reviewer_notes\n"
        "2026-12-08T09:13:47+00:00,SSO login failed after SAML cert update,bug,0.1584,authentication,Confirmed SSO issue\n"
        "2026-12-08T09:14:00+00:00,Duplicate GST charge on renewal invoice,billing,0.2188,,Looks accurate\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(review_queue, "REVIEW_QUEUE_PATH", queue_path)
    monkeypatch.setattr(review_queue, "DEFAULT_FEEDBACK_LOG_PATH", feedback_csv)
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
        "load_review_queue",
        lambda **kwargs: review_queue.load_review_queue(**kwargs, queue_path=queue_path),
    )
    monkeypatch.setattr(
        review_router,
        "update_review_status",
        lambda **kwargs: review_queue.update_review_status(**kwargs, queue_path=queue_path),
    )
    monkeypatch.setattr(
        review_router,
        "sync_disputed_feedback",
        lambda: review_queue.sync_disputed_feedback(
            feedback_log_path=feedback_csv, queue_path=queue_path
        ),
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
    }
    predict_module.clear_artifact_cache()


def test_low_confidence_predictions_auto_queued(isolated_day6_env: dict[str, Path]) -> None:
    """Verify low-confidence predictions are automatically inserted into the review queue."""
    resp1 = client.post("/predict", json={"text": "help please"})
    resp2 = client.post("/predict", json={"text": "something is broken check asap"})
    assert resp1.status_code == 200
    assert resp2.status_code == 200
    assert resp1.json()["queued_for_review"] is True
    assert resp2.json()["queued_for_review"] is True

    queue_resp = client.get("/review-queue", params={"status": "pending"})
    assert queue_resp.status_code == 200
    body = queue_resp.json()
    assert body["total"] == 2
    texts = {item["text"] for item in body["items"]}
    assert "help please" in texts
    assert "something is broken check asap" in texts


def test_sync_disputed_feedback_is_idempotent(isolated_day6_env: dict[str, Path]) -> None:
    """Verify Day 5 disputed feedback records are pushed once to the review queue."""
    first = client.post("/review-queue/sync-feedback")
    assert first.status_code == 200
    assert first.json()["disputed"] == 1
    assert first.json()["added"] == 1

    second = client.post("/review-queue/sync-feedback")
    assert second.status_code == 200
    assert second.json()["added"] == 0
    assert second.json()["skipped_existing"] == 1


def test_approve_reject_defer_and_controlled_retrain_flow(
    isolated_day6_env: dict[str, Path],
) -> None:
    """Verify review actions, retraining on approved data only, versioning, and activation."""
    # Retraining before any approved item should be blocked.
    blocked = client.post("/models/retrain", json={})
    assert blocked.status_code == 400

    # Queue two low-confidence predictions.
    p1 = client.post("/predict", json={"text": "help please", "ticket_id": "RQ-TEST-1"}).json()
    p2 = client.post(
        "/predict",
        json={"text": "random unclear text", "ticket_id": "RQ-TEST-2"},
    ).json()
    assert p1["review_ticket_id"] == "RQ-TEST-1"
    assert p2["review_ticket_id"] == "RQ-TEST-2"

    # Approve one with corrected label, reject the other.
    approve_resp = client.post(
        "/review-queue/RQ-TEST-1/approve",
        json={
            "reviewer": "Ananya (Support Lead)",
            "suggested_label": "general",
            "review_comment": "Confirmed general inquiry",
        },
    )
    assert approve_resp.status_code == 200
    approved_item = approve_resp.json()["item"]
    assert approved_item["status"] == "approved"
    assert approved_item["reviewer"] == "Ananya (Support Lead)"
    assert approved_item["suggested_label"] == "general"
    assert approved_item["reviewed_at"] is not None

    reject_resp = client.post(
        "/review-queue/RQ-TEST-2/reject",
        json={
            "reviewer": "Ananya (Support Lead)",
            "review_comment": "Spam / duplicate test ticket",
        },
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["item"]["status"] == "rejected"

    # Trigger controlled retraining.
    retrain_resp = client.post("/models/retrain", json={"auto_activate": False})
    assert retrain_resp.status_code == 200
    report = retrain_resp.json()["report"]
    assert report["new_version_id"] == "v2"
    assert report["approved_samples_used"] == 1
    assert report["approved_ticket_ids"] == ["RQ-TEST-1"]
    assert report["active_version_after_retraining"] == "v1"
    assert (isolated_day6_env["models_dir"] / "ticket_model_v2.joblib").exists()
    assert len(list(isolated_day6_env["reports_dir"].glob("retraining_report_*.json"))) == 1

    # Check GET /models/versions shows v1 (active) and v2 (inactive).
    versions_resp = client.get("/models/versions")
    assert versions_resp.status_code == 200
    versions_data = versions_resp.json()
    assert versions_data["active_version"] == "v1"
    assert versions_data["total_versions"] == 2
    by_id = {v["version_id"]: v for v in versions_data["versions"]}
    assert by_id["v1"]["is_active"] is True
    assert by_id["v2"]["is_active"] is False

    # Activate v2 and verify subsequent predictions use v2.
    act_resp = client.post("/models/activate/v2")
    assert act_resp.status_code == 200
    assert act_resp.json()["active_version"] == "v2"

    pred_after = client.post(
        "/predict", json={"text": "Production Kubernetes pods stuck in ImagePullBackOff"}
    )
    assert pred_after.status_code == 200
    assert pred_after.json()["model_version"] == "v2"

    # Switch back to v1 and verify.
    act_v1 = client.post("/models/activate/v1")
    assert act_v1.status_code == 200
    pred_v1 = client.post(
        "/predict", json={"text": "Production Kubernetes pods stuck in ImagePullBackOff"}
    )
    assert pred_v1.status_code == 200
    assert pred_v1.json()["model_version"] == "v1"
