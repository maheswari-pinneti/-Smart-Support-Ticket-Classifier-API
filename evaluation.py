"""Evaluation utilities for VJ Assist AI - Smart Support Ticket Classifier.

Computes classification metrics (accuracy, macro precision/recall/F1, per-class
metrics, and confusion matrix) and persists evaluation reports to ``reports/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_evaluation_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    label_names: Sequence[str] | None = None,
    y_prob: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Compute overall, per-class, and confusion matrix metrics."""
    y_true_list = [str(label) for label in y_true]
    y_pred_list = [str(label) for label in y_pred]

    if not y_true_list:
        raise ValueError("y_true cannot be empty.")
    if len(y_true_list) != len(y_pred_list):
        raise ValueError("y_true and y_pred must have the same length.")

    if label_names is None:
        labels = sorted(set(y_true_list) | set(y_pred_list))
    else:
        labels = [str(label) for label in label_names]

    accuracy = float(accuracy_score(y_true_list, y_pred_list))
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true_list,
        y_pred_list,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    report_dict = classification_report(
        y_true_list,
        y_pred_list,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for label in labels:
        stats = report_dict.get(label, {})
        per_class[label] = {
            "precision": round(float(stats.get("precision", 0.0)), 4),
            "recall": round(float(stats.get("recall", 0.0)), 4),
            "f1_score": round(float(stats.get("f1-score", 0.0)), 4),
            "support": int(stats.get("support", 0)),
        }

    cm = confusion_matrix(y_true_list, y_pred_list, labels=labels)

    metrics: dict[str, Any] = {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "total_evaluated": len(y_true_list),
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    if y_prob is not None:
        probs = np.asarray(y_prob, dtype=float)
        if len(probs) == len(y_true_list) and probs.ndim == 2 and probs.shape[1] > 0:
            max_confidences = np.max(probs, axis=1)
            metrics["mean_confidence"] = round(float(np.mean(max_confidences)), 4)

    return metrics


def save_confusion_matrix_json(
    labels: Sequence[str],
    matrix: Sequence[Sequence[int]],
    output_path: Path | str,
) -> Path:
    """Save confusion matrix data with axis labels to a JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels": list(labels),
        "matrix": [list(map(int, row)) for row in matrix],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def save_metrics_report(
    metrics: dict[str, Any],
    class_distribution: dict[str, int],
    metadata: dict[str, Any],
    output_path: Path | str,
) -> Path:
    """Save overall metrics, per-class metrics, class distribution, and metadata."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "overall_metrics": {
            "accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            **(
                {"mean_confidence": metrics["mean_confidence"]}
                if "mean_confidence" in metrics
                else {}
            ),
        },
        "per_class_metrics": metrics["per_class"],
        "class_distribution": class_distribution,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
