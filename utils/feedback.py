"""Feedback logging utilities for VJ Assist AI.

Stores reviewer feedback (low-confidence reviews and label corrections)
in ``data/feedback_log.csv`` for future model retraining.
"""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
FEEDBACK_LOG_PATH = BASE_DIR / "data" / "feedback_log.csv"

FEEDBACK_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "ticket_id",
    "ticket_text",
    "predicted_label",
    "confidence",
    "corrected_label",
    "reviewer_notes",
    "metadata",
)


def append_feedback(
    ticket_text: str,
    predicted_label: str,
    confidence: float,
    corrected_label: str | None = None,
    reviewer_notes: str | None = None,
    ticket_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    log_path: Path | str = FEEDBACK_LOG_PATH,
) -> dict[str, Any]:
    """Append a single reviewer feedback record to the CSV feedback store."""
    cleaned_ticket = ticket_text.strip()
    cleaned_predicted = predicted_label.strip()
    if not cleaned_ticket:
        raise ValueError("ticket_text cannot be empty.")
    if not cleaned_predicted:
        raise ValueError("predicted_label cannot be empty.")

    resolved_ticket_id = (
        ticket_id.strip()
        if ticket_id and ticket_id.strip()
        else f"FB-{uuid.uuid4().hex[:8].upper()}"
    )

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ticket_id": resolved_ticket_id,
        "ticket_text": cleaned_ticket,
        "predicted_label": cleaned_predicted,
        "confidence": round(float(confidence), 4),
        "corrected_label": (corrected_label or "").strip(),
        "reviewer_notes": (reviewer_notes or "").strip(),
        "metadata": json.dumps(metadata) if metadata else "",
    }

    write_header = not path.exists() or path.stat().st_size == 0
    fieldnames: tuple[str, ...] | list[str] = FEEDBACK_COLUMNS
    if not write_header:
        with path.open("r", encoding="utf-8", newline="") as read_handle:
            existing_reader = csv.reader(read_handle)
            header = next(existing_reader, None)
            if header:
                fieldnames = header

    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, extrasaction="ignore"
        )
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    return record


def load_recent_feedback(
    limit: int = 20,
    log_path: Path | str = FEEDBACK_LOG_PATH,
) -> list[dict[str, Any]]:
    """Load up to ``limit`` most recent feedback records (newest first)."""
    path = Path(log_path)
    if not path.exists() or path.stat().st_size == 0:
        return []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader if row]

    if limit <= 0:
        return []
    return list(reversed(rows[-limit:]))
