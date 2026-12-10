"""Configuration management for VJ Assist AI API.

Loads settings from ``config.json`` at the repository root and allows
overriding any setting via environment variables (prefixed with ``VJ_``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"


def _resolve_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else BASE_DIR / path


@dataclass(frozen=True)
class AppConfig:
    """Resolved runtime configuration for the FastAPI service."""

    service_name: str
    service_version: str
    review_threshold: float
    top_k_features: int
    model_version: str
    logging_level: str
    tickets_csv: Path
    processed_tickets_csv: Path
    review_queue_json: Path
    feedback_log_csv: Path
    model_registry_json: Path
    models_dir: Path
    reports_dir: Path
    log_file: Path


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load configuration from JSON file with environment variable overrides."""
    raw: dict[str, Any] = {}
    path = Path(config_path)
    if path.exists() and path.stat().st_size > 0:
        raw = json.loads(path.read_text(encoding="utf-8"))

    paths_cfg = raw.get("paths", {}) if isinstance(raw.get("paths"), dict) else {}

    threshold_raw = os.environ.get(
        "VJ_REVIEW_THRESHOLD", raw.get("review_threshold", 0.65)
    )
    threshold = float(threshold_raw)
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"review_threshold must be between 0.0 and 1.0, got {threshold}"
        )

    top_k = int(os.environ.get("VJ_TOP_K_FEATURES", raw.get("top_k_features", 5)))
    logging_level = str(
        os.environ.get("VJ_LOG_LEVEL", raw.get("logging_level", "INFO"))
    ).upper()

    return AppConfig(
        service_name=str(raw.get("service_name", "VJ Assist AI API")),
        service_version=str(raw.get("service_version", "1.0.0")),
        review_threshold=threshold,
        top_k_features=top_k,
        model_version=str(
            os.environ.get("VJ_MODEL_VERSION", raw.get("model_version", "active"))
        ),
        logging_level=logging_level,
        tickets_csv=_resolve_path(
            os.environ.get("VJ_TICKETS_CSV", paths_cfg.get("tickets_csv", "data/tickets.csv"))
        ),
        processed_tickets_csv=_resolve_path(
            os.environ.get(
                "VJ_PROCESSED_TICKETS_CSV",
                paths_cfg.get("processed_tickets_csv", "data/processed_tickets.csv"),
            )
        ),
        review_queue_json=_resolve_path(
            os.environ.get(
                "VJ_REVIEW_QUEUE_PATH",
                paths_cfg.get("review_queue_json", "data/review_queue/review_queue.json"),
            )
        ),
        feedback_log_csv=_resolve_path(
            os.environ.get(
                "VJ_FEEDBACK_LOG_PATH",
                paths_cfg.get("feedback_log_csv", "data/feedback_log.csv"),
            )
        ),
        model_registry_json=_resolve_path(
            os.environ.get(
                "VJ_MODEL_REGISTRY_PATH",
                paths_cfg.get("model_registry_json", "metadata/model_registry.json"),
            )
        ),
        models_dir=_resolve_path(
            os.environ.get("VJ_MODELS_DIR", paths_cfg.get("models_dir", "models"))
        ),
        reports_dir=_resolve_path(
            os.environ.get("VJ_REPORTS_DIR", paths_cfg.get("reports_dir", "reports"))
        ),
        log_file=_resolve_path(
            os.environ.get("VJ_LOG_FILE", paths_cfg.get("log_file", "logs/app.log"))
        ),
    )


settings = load_config()
