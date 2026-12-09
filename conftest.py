"""Shared pytest configuration to isolate live review queue storage during tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import predict_router
from utils import review_queue


@pytest.fixture(autouse=True)
def _isolate_live_review_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prevent test POST /predict calls from mutating data/review_queue/review_queue.json."""
    isolated_queue = tmp_path / "review_queue.json"
    monkeypatch.setattr(review_queue, "REVIEW_QUEUE_PATH", isolated_queue)
    monkeypatch.setattr(
        predict_router,
        "enqueue_review_item",
        lambda **kwargs: review_queue.enqueue_review_item(
            **kwargs, queue_path=isolated_queue
        ),
    )
