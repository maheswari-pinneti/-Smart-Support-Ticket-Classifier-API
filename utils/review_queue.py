"""Human-in-the-loop review queue persistence and Day 5 feedback sync."""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
REVIEW_QUEUE_DIR = BASE_DIR / "data" / "review_queue"
REVIEW_QUEUE_PATH = REVIEW_QUEUE_DIR / "review_queue.json"
FEEDBACK_DIR = BASE_DIR / "data" / "feedback"
DEFAULT_FEEDBACK_LOG_PATH = BASE_DIR / "data" / "feedback_log.csv"

VALID_REVIEW_STATUSES: tuple[str, ...] = ("pending", "approved", "rejected", "deferred")
ACTION_TO_STATUS: dict[str, str] = {
    "approve": "approved",
    "reject": "rejected",
    "defer": "deferred",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def ensure_review_queue_store(queue_path: Path | str = REVIEW_QUEUE_PATH) -> Path:
    """Ensure the review queue directory and JSON store exist."""
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    path = Path(queue_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        path.write_text("[]\n", encoding="utf-8")
    return path


def load_review_queue(
    queue_path: Path | str = REVIEW_QUEUE_PATH,
    status: str | None = None,
    source: str | None = None,
) -> list[dict[str, Any]]:
    """Load review queue items, optionally filtered by status and/or source."""
    path = ensure_review_queue_store(queue_path)
    raw = path.read_text(encoding="utf-8").strip()
    items: list[dict[str, Any]] = json.loads(raw) if raw else []
    if not isinstance(items, list):
        raise ValueError(f"Review queue at '{path}' must be a JSON list.")

    if status is not None:
        norm_status = status.strip().lower()
        if norm_status not in VALID_REVIEW_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Must be one of: {', '.join(VALID_REVIEW_STATUSES)}"
            )
        items = [item for item in items if str(item.get("status", "")).lower() == norm_status]

    if source is not None:
        norm_source = source.strip().lower()
        items = [item for item in items if str(item.get("source", "")).lower() == norm_source]

    return items


def save_review_queue(
    items: list[dict[str, Any]],
    queue_path: Path | str = REVIEW_QUEUE_PATH,
) -> Path:
    """Persist the review queue list to JSON."""
    path = ensure_review_queue_store(queue_path)
    path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    return path


def enqueue_review_item(
    text: str,
    predicted_category: str,
    confidence: float | None,
    source: str = "prediction",
    suggested_label: str | None = None,
    ticket_id: str | None = None,
    review_comment: str | None = None,
    model_version: str | None = None,
    queue_path: Path | str = REVIEW_QUEUE_PATH,
) -> tuple[dict[str, Any], bool]:
    """Insert a ticket into the review queue if not already present.

    Returns ``(item, created)`` where ``created`` is ``False`` if a matching
    ``ticket_id`` or an identical pending/existing normalized text is already queued.
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Ticket text cannot be empty.")

    cleaned_pred = predicted_category.strip().lower()
    if not cleaned_pred:
        raise ValueError("predicted_category cannot be empty.")

    items = load_review_queue(queue_path=queue_path)
    norm_text = _normalize_text(cleaned_text)

    if ticket_id:
        for existing in items:
            if existing.get("ticket_id") == ticket_id:
                return existing, False

    for existing in items:
        existing_norm = _normalize_text(str(existing.get("text", "")))
        if existing_norm == norm_text and (
            existing.get("status") == "pending" or source == "feedback"
        ):
            return existing, False

    new_id = ticket_id.strip() if ticket_id and ticket_id.strip() else f"RQ-{uuid.uuid4().hex[:8].upper()}"
    item: dict[str, Any] = {
        "ticket_id": new_id,
        "text": cleaned_text,
        "predicted_category": cleaned_pred,
        "confidence": round(float(confidence), 4) if confidence is not None else None,
        "source": source.strip().lower(),
        "suggested_label": suggested_label.strip().lower() if suggested_label and suggested_label.strip() else None,
        "status": "pending",
        "reviewer": None,
        "review_comment": review_comment.strip() if review_comment and review_comment.strip() else None,
        "model_version": model_version,
        "created_at": _utc_now_iso(),
        "reviewed_at": None,
    }
    items.append(item)
    save_review_queue(items, queue_path=queue_path)
    return item, True


def update_review_status(
    ticket_id: str,
    action: str,
    reviewer: str,
    review_comment: str | None = None,
    suggested_label: str | None = None,
    queue_path: Path | str = REVIEW_QUEUE_PATH,
) -> dict[str, Any]:
    """Apply a reviewer action (approve, reject, defer) to a queued item."""
    norm_action = action.strip().lower()
    if norm_action not in ACTION_TO_STATUS:
        raise ValueError(
            f"Unsupported review action '{action}'. Must be one of: {', '.join(ACTION_TO_STATUS)}"
        )

    cleaned_reviewer = reviewer.strip()
    if not cleaned_reviewer:
        raise ValueError("reviewer name cannot be empty.")

    items = load_review_queue(queue_path=queue_path)
    target_idx = next(
        (idx for idx, item in enumerate(items) if item.get("ticket_id") == ticket_id),
        None,
    )
    if target_idx is None:
        raise KeyError(f"Review queue item '{ticket_id}' not found.")

    item = dict(items[target_idx])
    new_status = ACTION_TO_STATUS[norm_action]

    if suggested_label is not None and suggested_label.strip():
        item["suggested_label"] = suggested_label.strip().lower()

    if new_status == "approved":
        final_label = str(item.get("suggested_label") or "").strip().lower()
        if not final_label:
            raise ValueError(
                "Approving a review item requires a non-empty 'suggested_label'."
            )
        item["suggested_label"] = final_label

    item["status"] = new_status
    item["reviewer"] = cleaned_reviewer
    if review_comment is not None:
        item["review_comment"] = review_comment.strip() or None
    item["reviewed_at"] = _utc_now_iso()

    items[target_idx] = item
    save_review_queue(items, queue_path=queue_path)
    return item


def sync_disputed_feedback(
    feedback_log_path: Path | str = DEFAULT_FEEDBACK_LOG_PATH,
    queue_path: Path | str = REVIEW_QUEUE_PATH,
) -> dict[str, Any]:
    """Push disputed Day 5 feedback records into the review queue if not already present."""
    ensure_review_queue_store(queue_path)
    fb_path = Path(feedback_log_path)
    if not fb_path.exists() or fb_path.stat().st_size == 0:
        return {"scanned": 0, "disputed": 0, "added": 0, "skipped_existing": 0}

    with fb_path.open("r", encoding="utf-8", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle) if row]

    disputed_count = 0
    added_count = 0
    skipped_count = 0

    for row in rows:
        ticket_text = str(row.get("ticket_text", "")).strip()
        predicted_label = str(row.get("predicted_label", "")).strip().lower()
        corrected_label = str(row.get("corrected_label", "")).strip().lower()
        reviewer_notes = str(row.get("reviewer_notes", "")).strip() or None

        if not ticket_text or not predicted_label:
            continue
        if not corrected_label or corrected_label == predicted_label:
            continue

        disputed_count += 1
        raw_conf = row.get("confidence", "")
        try:
            confidence = float(raw_conf) if str(raw_conf).strip() != "" else None
        except ValueError:
            confidence = None

        _, created = enqueue_review_item(
            text=ticket_text,
            predicted_category=predicted_label,
            confidence=confidence,
            source="feedback",
            suggested_label=corrected_label,
            review_comment=reviewer_notes,
            queue_path=queue_path,
        )
        if created:
            added_count += 1
        else:
            skipped_count += 1

    return {
        "scanned": len(rows),
        "disputed": disputed_count,
        "added": added_count,
        "skipped_existing": skipped_count,
    }


def get_approved_training_samples(
    queue_path: Path | str = REVIEW_QUEUE_PATH,
) -> list[dict[str, str]]:
    """Return approved review queue items that have a final corrected label."""
    approved = load_review_queue(queue_path=queue_path, status="approved")
    samples: list[dict[str, str]] = []
    for item in approved:
        text = str(item.get("text", "")).strip()
        label = str(item.get("suggested_label") or "").strip().lower()
        if text and label:
            samples.append(
                {
                    "ticket_id": str(item.get("ticket_id", "")),
                    "text": text,
                    "category": label,
                }
            )
    return samples
