"""Baseline ML training pipeline for VJ Assist AI - Smart Support Ticket Classifier.

Loads the preprocessed Day 2 dataset (data/processed_tickets.csv), splits it
into reproducible train/test sets, vectorizes ticket text with TF-IDF, trains a
lightweight Multinomial Naive Bayes baseline classifier, prints evaluation
metrics, and persists the trained model and vectorizer to artifacts/.

Run from the project root:
    python train_model.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "trained_model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.25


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

    # Prefer Day 2's combined 'model_text' column, falling back to subject + description.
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


def train_and_evaluate(
    csv_path: Path | str = DATA_PATH,
    model_path: Path | str = MODEL_PATH,
    vectorizer_path: Path | str = VECTORIZER_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[MultinomialNB, TfidfVectorizer, float]:
    """Train TF-IDF + MultinomialNB classifier, print metrics, and save artifacts."""
    df = load_training_dataset(csv_path)
    X = df["clean_text"]
    y = df["category"]

    # Use stratified split only when every class has at least 2 samples.
    stratify_target = y if int(y.value_counts().min()) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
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
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.5)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, zero_division=0)

    print("=== VJ Assist AI - Baseline Model Training ===")
    print(f"Dataset path      : {csv_path}")
    print(f"Total samples     : {len(df)}")
    print(f"Train / Test split: {len(X_train)} / {len(X_test)}")
    print(f"Unique categories : {y.nunique()}")
    print(f"Test Accuracy     : {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    out_model = Path(model_path)
    out_vectorizer = Path(vectorizer_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_vectorizer.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out_model)
    joblib.dump(vectorizer, out_vectorizer)

    print(f"Saved model artifact     : {out_model}")
    print(f"Saved vectorizer artifact: {out_vectorizer}")

    return model, vectorizer, accuracy


if __name__ == "__main__":
    train_and_evaluate()
