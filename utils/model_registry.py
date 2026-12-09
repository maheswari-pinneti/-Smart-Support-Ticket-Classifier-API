"""Model version registry management for VJ Assist AI."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA_DIR = BASE_DIR / "metadata"
MODEL_REGISTRY_PATH = METADATA_DIR / "model_registry.json"
LEGACY_METRICS_PATH = BASE_DIR / "reports" / "metrics_latest.json"
DEFAULT_MODEL_ARTIFACT = BASE_DIR / "artifacts" / "trained_model.pkl"
DEFAULT_VECTORIZER_ARTIFACT = BASE_DIR / "artifacts" / "vectorizer.pkl"


def _to_repo_relative(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(BASE_DIR.resolve())).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


def resolve_repo_path(path_str: str | Path) -> Path:
    """Resolve a repo-relative or absolute path to a Path object."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return BASE_DIR / p


def _build_legacy_v1_entry(
    legacy_metrics_path: Path | str = LEGACY_METRICS_PATH,
) -> dict[str, Any]:
    """Create a v1 registry entry from existing Day 4/5 metadata and artifacts."""
    metrics_path = Path(legacy_metrics_path)
    training_time = datetime.now(timezone.utc).isoformat()
    algorithm = "MultinomialNB(alpha=0.5)"
    dataset_rows = 30
    metrics_summary: dict[str, Any] = {}

    if metrics_path.exists() and metrics_path.stat().st_size > 0:
        legacy = json.loads(metrics_path.read_text(encoding="utf-8"))
        meta = legacy.get("metadata", {})
        overall = legacy.get("overall_metrics", {})
        training_time = str(meta.get("timestamp") or training_time)
        algorithm = str(meta.get("algorithm") or algorithm)
        dataset_rows = int(meta.get("total_rows") or dataset_rows)
        metrics_summary = {
            k: overall[k]
            for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "mean_confidence")
            if k in overall
        }

    return {
        "version_id": "v1",
        "training_time": training_time,
        "dataset_version": "processed_tickets_v1",
        "dataset_rows": dataset_rows,
        "approved_feedback_used": 0,
        "algorithm": algorithm,
        "metrics_summary": metrics_summary,
        "artifact_path": _to_repo_relative(DEFAULT_MODEL_ARTIFACT),
        "vectorizer_path": _to_repo_relative(DEFAULT_VECTORIZER_ARTIFACT),
        "is_active": True,
    }


def ensure_model_registry(
    registry_path: Path | str = MODEL_REGISTRY_PATH,
    legacy_metrics_path: Path | str = LEGACY_METRICS_PATH,
) -> dict[str, Any]:
    """Ensure ``metadata/model_registry.json`` exists in versioned format."""
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 0:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("versions"), list):
            return data

        # Convert an older unversioned metadata dict into a versioned registry.
        v1_entry = _build_legacy_v1_entry(legacy_metrics_path=legacy_metrics_path)
        if isinstance(data, dict):
            if "timestamp" in data:
                v1_entry["training_time"] = str(data["timestamp"])
            if "algorithm" in data:
                v1_entry["algorithm"] = str(data["algorithm"])
            if "overall_metrics" in data and isinstance(data["overall_metrics"], dict):
                v1_entry["metrics_summary"] = data["overall_metrics"]

        migrated = {"active_version": "v1", "versions": [v1_entry]}
        save_model_registry(migrated, registry_path=path)
        return migrated

    v1_entry = _build_legacy_v1_entry(legacy_metrics_path=legacy_metrics_path)
    registry = {"active_version": "v1", "versions": [v1_entry]}
    save_model_registry(registry, registry_path=path)
    return registry


def load_model_registry(
    registry_path: Path | str = MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Load the model registry, initializing or migrating it if needed."""
    return ensure_model_registry(registry_path=registry_path)


def save_model_registry(
    registry: dict[str, Any],
    registry_path: Path | str = MODEL_REGISTRY_PATH,
) -> Path:
    """Persist the model registry JSON file."""
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return path


def get_active_model_entry(
    registry_path: Path | str = MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Return metadata for the currently active model version."""
    registry = load_model_registry(registry_path=registry_path)
    active_id = registry.get("active_version")
    versions = registry.get("versions", [])

    for entry in versions:
        if entry.get("version_id") == active_id:
            return entry
    for entry in versions:
        if entry.get("is_active"):
            return entry
    if versions:
        return versions[-1]
    raise ValueError("Model registry contains no model versions.")


def get_model_version(
    version_id: str,
    registry_path: Path | str = MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Return metadata for a specific ``version_id``, or raise ``KeyError``."""
    registry = load_model_registry(registry_path=registry_path)
    for entry in registry.get("versions", []):
        if entry.get("version_id") == version_id:
            return entry
    raise KeyError(f"Model version '{version_id}' not found in registry.")


def next_version_id(registry_path: Path | str = MODEL_REGISTRY_PATH) -> str:
    """Compute the next sequential version ID (e.g. v2, v3)."""
    registry = load_model_registry(registry_path=registry_path)
    max_num = 0
    for entry in registry.get("versions", []):
        vid = str(entry.get("version_id", ""))
        match = re.fullmatch(r"v(\d+)", vid)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"v{max_num + 1}"


def register_model_version(
    entry: dict[str, Any],
    activate: bool = False,
    registry_path: Path | str = MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Append a new model version entry to the registry."""
    registry = load_model_registry(registry_path=registry_path)
    version_id = str(entry["version_id"])

    if any(v.get("version_id") == version_id for v in registry["versions"]):
        raise ValueError(f"Model version '{version_id}' already exists in registry.")

    new_entry = dict(entry)
    if activate:
        for existing in registry["versions"]:
            existing["is_active"] = False
        new_entry["is_active"] = True
        registry["active_version"] = version_id
    else:
        new_entry["is_active"] = False

    registry["versions"].append(new_entry)
    save_model_registry(registry, registry_path=registry_path)
    return new_entry


def activate_model_version(
    version_id: str,
    registry_path: Path | str = MODEL_REGISTRY_PATH,
) -> dict[str, Any]:
    """Set ``version_id`` as the active model version in the registry."""
    registry = load_model_registry(registry_path=registry_path)
    target: dict[str, Any] | None = None
    for entry in registry.get("versions", []):
        if entry.get("version_id") == version_id:
            target = entry
            break

    if target is None:
        raise KeyError(f"Model version '{version_id}' not found in registry.")

    artifact_path = resolve_repo_path(target["artifact_path"])
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Artifact for version '{version_id}' not found at '{artifact_path}'."
        )

    for entry in registry["versions"]:
        entry["is_active"] = entry.get("version_id") == version_id
    registry["active_version"] = version_id

    save_model_registry(registry, registry_path=registry_path)
    return target
