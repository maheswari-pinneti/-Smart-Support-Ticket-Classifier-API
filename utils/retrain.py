"""Controlled retraining workflow using approved human-in-the-loop feedback."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from evaluation import compute_evaluation_metrics
from model.predict import clear_artifact_cache, load_artifacts
from preprocess import clean_text
from train_model import (
    DATA_PATH as DEFAULT_DATA_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    build_classifier,
    load_training_dataset,
)
from utils.model_registry import (
    MODEL_REGISTRY_PATH,
    get_active_model_entry,
    next_version_id,
    register_model_version,
    resolve_repo_path,
)
from utils.review_queue import REVIEW_QUEUE_PATH, get_approved_training_samples

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


def _evaluate_model_on_split(
    model: Any,
    vectorizer: Any,
    X_val: pd.Series,
    y_val: pd.Series,
) -> dict[str, Any]:
    """Evaluate a (model, vectorizer) pair on a validation split."""
    X_val_vec = vectorizer.transform(X_val)
    y_pred = model.predict(X_val_vec)
    y_prob = model.predict_proba(X_val_vec) if hasattr(model, "predict_proba") else None
    label_names = sorted(set(y_val.tolist()) | set(y_pred.tolist()))
    metrics = compute_evaluation_metrics(
        y_true=y_val.tolist(),
        y_pred=y_pred.tolist(),
        label_names=label_names,
        y_prob=y_prob,
    )
    summary = {
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
    }
    if "mean_confidence" in metrics:
        summary["mean_confidence"] = metrics["mean_confidence"]
    return summary


def retrain_from_approved_feedback(
    dataset_path: Path | str = DEFAULT_DATA_PATH,
    queue_path: Path | str = REVIEW_QUEUE_PATH,
    registry_path: Path | str = MODEL_REGISTRY_PATH,
    models_dir: Path | str = MODELS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    model_key: str = "multinomial_nb",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    auto_activate: bool = False,
    allow_empty_feedback: bool = False,
) -> dict[str, Any]:
    """Train a new versioned model artifact from base data + approved review items.

    Saves the new artifact to ``models/ticket_model_<version>.joblib``, registers
    it in ``metadata/model_registry.json`` without overwriting older artifacts,
    and writes a comparison report to ``reports/retraining_report_<timestamp>.json``.
    """
    base_df = load_training_dataset(dataset_path)[["clean_text", "category"]].copy()
    approved_samples = get_approved_training_samples(queue_path=queue_path)

    if not approved_samples and not allow_empty_feedback:
        raise ValueError(
            "No approved review items with a corrected label found. "
            "Approve at least one item before retraining."
        )

    approved_rows: list[dict[str, str]] = []
    approved_ticket_ids: list[str] = []
    for sample in approved_samples:
        cleaned = clean_text(sample["text"])
        label = sample["category"].strip().lower()
        if cleaned and label:
            approved_rows.append({"clean_text": cleaned, "category": label})
            approved_ticket_ids.append(sample["ticket_id"])

    if approved_rows:
        approved_df = pd.DataFrame(approved_rows)
        merged_df = pd.concat([base_df, approved_df], ignore_index=True)
    else:
        merged_df = base_df

    X = merged_df["clean_text"]
    y = merged_df["category"]
    stratify_target = y if int(y.value_counts().min()) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    active_entry = get_active_model_entry(registry_path=registry_path)
    previous_active_version = str(active_entry["version_id"])

    old_model_path = resolve_repo_path(active_entry["artifact_path"])
    old_vec_path = (
        resolve_repo_path(active_entry["vectorizer_path"])
        if active_entry.get("vectorizer_path")
        else None
    )
    old_model, old_vectorizer = load_artifacts(
        model_path=old_model_path,
        vectorizer_path=old_vec_path,
        force_reload=True,
    )
    old_metrics = _evaluate_model_on_split(old_model, old_vectorizer, X_val, y_val)

    new_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=2000,
    )
    X_train_vec = new_vectorizer.fit_transform(X_train)
    new_model, algorithm_name = build_classifier(model_key)
    new_model.fit(X_train_vec, y_train)
    new_metrics = _evaluate_model_on_split(new_model, new_vectorizer, X_val, y_val)

    now = datetime.now(timezone.utc)
    timestamp_iso = now.isoformat()
    timestamp_slug = now.strftime("%Y%m%d_%H%M%S_%f")[:19]
    version_id = next_version_id(registry_path=registry_path)
    dataset_version = f"processed_tickets+approved_{version_id}"

    out_models_dir = Path(models_dir)
    out_models_dir.mkdir(parents=True, exist_ok=True)
    artifact_file = out_models_dir / f"ticket_model_{version_id}.joblib"
    bundle = {
        "model": new_model,
        "vectorizer": new_vectorizer,
        "version_id": version_id,
        "algorithm": algorithm_name,
        "dataset_version": dataset_version,
        "trained_at": timestamp_iso,
    }
    joblib.dump(bundle, artifact_file)

    try:
        artifact_rel = str(artifact_file.resolve().relative_to(BASE_DIR.resolve())).replace("\\", "/")
    except ValueError:
        artifact_rel = str(artifact_file).replace("\\", "/")

    registry_entry = {
        "version_id": version_id,
        "training_time": timestamp_iso,
        "dataset_version": dataset_version,
        "dataset_rows": int(len(merged_df)),
        "approved_feedback_used": int(len(approved_rows)),
        "algorithm": algorithm_name,
        "metrics_summary": new_metrics,
        "artifact_path": artifact_rel,
        "vectorizer_path": None,
        "is_active": auto_activate,
    }
    registered = register_model_version(
        registry_entry,
        activate=auto_activate,
        registry_path=registry_path,
    )
    clear_artifact_cache()

    active_after = version_id if auto_activate else previous_active_version
    metric_deltas = {
        key: round(float(new_metrics[key] - old_metrics[key]), 4)
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
        if key in old_metrics and key in new_metrics
    }

    out_reports_dir = Path(reports_dir)
    out_reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_reports_dir / f"retraining_report_{timestamp_slug}.json"
    try:
        report_rel = str(report_file.resolve().relative_to(BASE_DIR.resolve())).replace("\\", "/")
    except ValueError:
        report_rel = str(report_file).replace("\\", "/")

    report: dict[str, Any] = {
        "report_id": f"retrain-{timestamp_slug}",
        "generated_at": timestamp_iso,
        "new_version_id": version_id,
        "previous_active_version": previous_active_version,
        "active_version_after_retraining": active_after,
        "auto_activated": auto_activate,
        "algorithm": algorithm_name,
        "dataset_version": dataset_version,
        "base_dataset_rows": int(len(base_df)),
        "approved_samples_used": int(len(approved_rows)),
        "approved_ticket_ids": approved_ticket_ids,
        "merged_dataset_rows": int(len(merged_df)),
        "train_rows": int(len(X_train)),
        "holdout_rows": int(len(X_val)),
        "artifact_path": artifact_rel,
        "old_model_metrics": old_metrics,
        "new_model_metrics": new_metrics,
        "metric_deltas": metric_deltas,
        "report_path": report_rel,
        "registry_entry": registered,
    }
    report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
