"""Baseline ML training, evaluation, and experiment tracking for VJ Assist AI.

Loads the preprocessed Day 2 dataset (data/processed_tickets.csv), splits it
into reproducible train/validation sets, vectorizes ticket text with TF-IDF,
trains a lightweight classifier (MultinomialNB or LogisticRegression), runs
evaluation via ``evaluation.py``, persists artifacts to ``artifacts/``, and
writes evaluation reports and experiment logs to ``reports/``.

Run from the project root:
    python train_model.py
    python train_model.py --model logistic_regression --notes "LogisticRegression baseline"
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from evaluation import (
    compute_evaluation_metrics,
    save_confusion_matrix_json,
    save_metrics_report,
)
from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "trained_model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.pkl"

REPORTS_DIR = BASE_DIR / "reports"
METRICS_LATEST_PATH = REPORTS_DIR / "metrics_latest.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.json"
EXPERIMENTS_LOG_PATH = REPORTS_DIR / "experiments.json"

RANDOM_STATE = 42
TEST_SIZE = 0.25
DEFAULT_THRESHOLD = 0.60

SUPPORTED_MODELS: dict[str, str] = {
    "multinomial_nb": "MultinomialNB(alpha=0.5)",
    "logistic_regression": "LogisticRegression(max_iter=1000, random_state=42)",
}


def build_classifier(model_key: str) -> tuple[Any, str]:
    """Instantiate a supported baseline classifier from its key."""
    normalized = model_key.strip().lower()
    if normalized == "multinomial_nb":
        return MultinomialNB(alpha=0.5), SUPPORTED_MODELS["multinomial_nb"]
    if normalized == "logistic_regression":
        return (
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            SUPPORTED_MODELS["logistic_regression"],
        )
    raise ValueError(
        f"Unsupported model '{model_key}'. Choose from: {', '.join(SUPPORTED_MODELS)}"
    )


def load_training_dataset(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load preprocessed tickets and validate required text and target columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{path}'. "
            "Run 'python preprocess.py' first."
        )

    df = pd.read_csv(path, keep_default_na=False)

    if "category" not in df.columns:
        raise ValueError("Dataset must contain a 'category' target column.")

    if "model_text" in df.columns:
        raw_text = df["model_text"].astype(str)
    elif {"subject", "description"}.issubset(df.columns):
        raw_text = (
            df["subject"].astype(str) + " " + df["description"].astype(str)
        ).str.strip()
    elif "issue_text" in df.columns:
        raw_text = df["issue_text"].astype(str)
    else:
        raise ValueError(
            "Dataset must contain 'model_text', 'subject'/'description', or 'issue_text'."
        )

    df = df.copy()
    df["clean_text"] = raw_text.map(clean_text)
    df["category"] = df["category"].astype(str).str.strip().str.lower()

    df = df[(df["clean_text"] != "") & (df["category"] != "")].reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid non-empty training records found in dataset.")

    return df


def append_experiment_record(
    record: dict[str, Any],
    experiments_path: Path | str = EXPERIMENTS_LOG_PATH,
) -> list[dict[str, Any]]:
    """Append a single experiment run record to ``reports/experiments.json``."""
    path = Path(experiments_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    if path.exists():
        content = path.read_text(encoding="utf-8").strip()
        if content:
            loaded = json.loads(content)
            if isinstance(loaded, list):
                history = loaded

    history.append(record)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def train_and_evaluate(
    csv_path: Path | str = DATA_PATH,
    model_path: Path | str = MODEL_PATH,
    vectorizer_path: Path | str = VECTORIZER_PATH,
    model_key: str = "multinomial_nb",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    threshold: float = DEFAULT_THRESHOLD,
    notes: str = "",
    metrics_path: Path | str = METRICS_LATEST_PATH,
    confusion_matrix_path: Path | str = CONFUSION_MATRIX_PATH,
    experiments_path: Path | str = EXPERIMENTS_LOG_PATH,
) -> dict[str, Any]:
    """Train classifier, evaluate on validation split, and persist artifacts & reports."""
    df = load_training_dataset(csv_path)
    X = df["clean_text"]
    y = df["category"]

    stratify_target = y if int(y.value_counts().min()) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=2000,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)

    model, algorithm_name = build_classifier(model_key)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_val_vec)
    y_prob = model.predict_proba(X_val_vec) if hasattr(model, "predict_proba") else None

    label_names = sorted(set(y_val.tolist()) | set(y_pred.tolist()))
    eval_metrics = compute_evaluation_metrics(
        y_true=y_val.tolist(),
        y_pred=y_pred.tolist(),
        label_names=label_names,
        y_prob=y_prob,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')[:19]}"
    class_distribution = {
        str(k): int(v) for k, v in y.value_counts().to_dict().items()
    }
    preprocessing_summary = (
        "lowercase + alphanumeric clean_text + TfidfVectorizer(ngram_range=(1, 2), "
        "stop_words='english', max_features=2000)"
    )

    metadata = {
        "run_id": run_id,
        "timestamp": timestamp,
        "algorithm": algorithm_name,
        "dataset_path": str(csv_path),
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "unique_categories": int(y.nunique()),
        "confidence_threshold": float(threshold),
    }

    print("=== VJ Assist AI - Model Training & Evaluation ===")
    print(f"Run ID            : {run_id}")
    print(f"Algorithm         : {algorithm_name}")
    print(f"Total samples     : {len(df)} (Train: {len(X_train)}, Val: {len(X_val)})")
    print(f"Accuracy          : {eval_metrics['accuracy']:.4f}")
    print(f"Macro Precision   : {eval_metrics['macro_precision']:.4f}")
    print(f"Macro Recall      : {eval_metrics['macro_recall']:.4f}")
    print(f"Macro F1-score    : {eval_metrics['macro_f1']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, zero_division=0))

    out_model = Path(model_path)
    out_vectorizer = Path(vectorizer_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_vectorizer.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_model)
    joblib.dump(vectorizer, out_vectorizer)

    saved_metrics_path = save_metrics_report(
        metrics=eval_metrics,
        class_distribution=class_distribution,
        metadata=metadata,
        output_path=metrics_path,
    )
    saved_cm_path = save_confusion_matrix_json(
        labels=eval_metrics["labels"],
        matrix=eval_metrics["confusion_matrix"],
        output_path=confusion_matrix_path,
    )

    experiment_record = {
        "run_id": run_id,
        "timestamp": timestamp,
        "algorithm": algorithm_name,
        "model_key": model_key,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "validation_size": int(len(X_val)),
        "preprocessing_summary": preprocessing_summary,
        "threshold": float(threshold),
        "metrics": {
            "accuracy": eval_metrics["accuracy"],
            "macro_precision": eval_metrics["macro_precision"],
            "macro_recall": eval_metrics["macro_recall"],
            "macro_f1": eval_metrics["macro_f1"],
        },
        "notes": notes or f"Baseline run using {model_key}",
    }
    append_experiment_record(experiment_record, experiments_path=experiments_path)

    print(f"Saved model artifact     : {out_model}")
    print(f"Saved vectorizer artifact: {out_vectorizer}")
    print(f"Saved latest metrics     : {saved_metrics_path}")
    print(f"Saved confusion matrix   : {saved_cm_path}")
    print(f"Appended experiment log  : {experiments_path}")

    return {
        "run_id": run_id,
        "algorithm": algorithm_name,
        "metrics": eval_metrics,
        "experiment": experiment_record,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for configurable training runs."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the VJ Assist AI ticket classifier."
    )
    parser.add_argument(
        "--model",
        default="multinomial_nb",
        choices=sorted(SUPPORTED_MODELS),
        help="Baseline classifier algorithm to train.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Confidence threshold below which manual_review is flagged.",
    )
    parser.add_argument(
        "--notes",
        default="",
        help="Optional notes to store in reports/experiments.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        model_key=args.model,
        threshold=args.threshold,
        notes=args.notes,
    )
