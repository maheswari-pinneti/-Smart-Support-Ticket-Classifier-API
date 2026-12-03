"""Ticket data ingestion and preprocessing pipeline for VJ Assist AI.

Loads raw support tickets from CSV, validates required columns, handles missing
or invalid values, normalizes text fields, engineers derived features, and saves
the ML-ready dataset to ``data/processed_tickets.csv``.

Run directly from the project root:
    python preprocess.py
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw_tickets.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ticket_id",
    "subject",
    "description",
    "priority",
    "channel",
    "category",
)

VALID_PRIORITIES: set[str] = {"low", "medium", "high", "critical"}
VALID_CHANNELS: set[str] = {"email", "portal", "chat"}
URGENT_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "asap",
    "down",
    "error",
    "failed",
    "issue",
)
URGENT_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(word) for word in URGENT_KEYWORDS) + r")\b"
)


def load_raw_tickets(
    csv_path: Path | str = RAW_DATA_PATH,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> pd.DataFrame:
    """Load raw support tickets from CSV and verify required columns exist."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw ticket dataset not found at: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    missing_cols = sorted(set(required_columns) - set(df.columns))
    if missing_cols:
        raise ValueError(
            f"Missing required CSV columns: {', '.join(missing_cols)}"
        )

    return df


def clean_text(value: object) -> str:
    """Normalize a text field by lowercasing, removing symbols, and trimming spaces."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""

    text = str(value).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_categorical(
    series: pd.Series,
    default: str,
    valid_values: set[str] | None = None,
) -> pd.Series:
    """Fill missing/blank/invalid categorical values with a sensible default."""
    cleaned = series.fillna("").astype(str).str.strip().str.lower()
    cleaned = cleaned.replace("", default)
    if valid_values is not None:
        cleaned = cleaned.where(cleaned.isin(valid_values), default)
    return cleaned


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing metadata defaults and drop rows with no ticket text."""
    result = df.copy()

    result["ticket_id"] = result["ticket_id"].fillna("").astype(str).str.strip()
    result["subject"] = result["subject"].fillna("").astype(str).str.strip()
    result["description"] = result["description"].fillna("").astype(str).str.strip()

    has_text = (result["subject"] != "") | (result["description"] != "")
    result = result.loc[has_text].copy()

    result["priority"] = _normalize_categorical(
        result["priority"], default="medium", valid_values=VALID_PRIORITIES
    )
    result["channel"] = _normalize_categorical(
        result["channel"], default="portal", valid_values=VALID_CHANNELS
    )
    result["category"] = _normalize_categorical(
        result["category"], default="general"
    )

    return result.reset_index(drop=True)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean text columns, build ``model_text``, and compute derived features."""
    result = df.copy()

    result["subject"] = result["subject"].map(clean_text)
    result["description"] = result["description"].map(clean_text)

    combined = (
        result["subject"].str.cat(result["description"], sep=" ")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    result["model_text"] = combined

    result["text_length"] = result["model_text"].str.len().astype(int)
    result["word_count"] = np.where(
        result["model_text"] == "",
        0,
        result["model_text"].str.split().str.len(),
    ).astype(int)
    result["has_urgent_words"] = result["model_text"].str.contains(
        URGENT_PATTERN, regex=True
    )

    return result


def preprocess_tickets(
    input_path: Path | str = RAW_DATA_PATH,
    output_path: Path | str = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Run the end-to-end preprocessing pipeline and save processed CSV."""
    raw_df = load_raw_tickets(input_path)
    rows_before = len(raw_df)

    cleaned_df = handle_missing_values(raw_df)
    processed_df = add_derived_features(cleaned_df)
    rows_after = len(processed_df)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(out_path, index=False)

    urgent_count = int(processed_df["has_urgent_words"].sum())
    print("=== Ticket Preprocessing Summary ===")
    print(f"Input file        : {input_path}")
    print(f"Output file       : {out_path}")
    print(f"Rows before clean : {rows_before}")
    print(f"Rows dropped      : {rows_before - rows_after}")
    print(f"Rows after clean  : {rows_after}")
    print(f"Urgent tickets    : {urgent_count}")

    return processed_df


if __name__ == "__main__":
    preprocess_tickets()
