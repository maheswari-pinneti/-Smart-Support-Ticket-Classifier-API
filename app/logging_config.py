"""Structured application logging for VJ Assist AI API.

Writes structured JSON log lines to both the console and ``logs/app.log``
including timestamp, endpoint, event type, status, and key identifiers.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import settings

LOGGER_NAME = "vj_assist_ai"


def configure_logging(
    log_file: Path | str | None = None,
    level: str | None = None,
) -> logging.Logger:
    """Configure console and file handlers for structured application logging."""
    target_file = Path(log_file) if log_file is not None else settings.log_file
    target_file.parent.mkdir(parents=True, exist_ok=True)

    log_level_name = (level or settings.logging_level or "INFO").upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(log_level)
    logger.propagate = False

    # Reset existing handlers so reconfiguration (e.g., in tests) uses the new path.
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter("%(message)s")

    file_handler = logging.FileHandler(target_file, encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def get_logger() -> logging.Logger:
    """Return the configured application logger, initializing it if needed."""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        return configure_logging()
    return logger


def log_event(
    endpoint: str,
    event_type: str,
    status: str,
    level: int = logging.INFO,
    **identifiers: Any,
) -> dict[str, Any]:
    """Emit a structured JSON log entry to console and ``logs/app.log``."""
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": logging.getLevelName(level),
        "endpoint": endpoint,
        "event_type": event_type,
        "status": status,
    }
    for key, value in identifiers.items():
        if value is not None:
            payload[key] = value

    get_logger().log(level, json.dumps(payload, default=str))
    return payload
