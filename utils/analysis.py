"""Validation error analysis and HTML dashboard rendering for VJ Assist AI."""

from __future__ import annotations

import html
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from evaluation import compute_evaluation_metrics
from model.predict import REVIEW_THRESHOLD, predict_ticket_category
from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed_tickets.csv"
DEFAULT_TEST_SIZE = 0.25
DEFAULT_RANDOM_STATE = 42


def _load_validation_split(
    csv_path: Path | str = PROCESSED_DATA_PATH,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Load processed tickets and reproduce the deterministic validation split."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{path}'. Run 'python preprocess.py' first."
        )

    df = pd.read_csv(path, keep_default_na=False)
    if "category" not in df.columns:
        raise ValueError("Dataset must contain a 'category' column.")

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

    work_df = df.copy()
    work_df["raw_text"] = raw_text
    work_df["clean_text"] = raw_text.map(clean_text)
    work_df["category"] = work_df["category"].astype(str).str.strip().str.lower()
    if "ticket_id" not in work_df.columns:
        work_df["ticket_id"] = [f"VAL-{i + 1}" for i in range(len(work_df))]

    work_df = work_df[
        (work_df["clean_text"] != "") & (work_df["category"] != "")
    ].reset_index(drop=True)
    if work_df.empty:
        raise ValueError("No valid validation records found in dataset.")

    y = work_df["category"]
    stratify_target = y if int(y.value_counts().min()) >= 2 else None
    _, val_df = train_test_split(
        work_df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )
    return val_df.reset_index(drop=True)


def run_validation_analysis(
    csv_path: Path | str = PROCESSED_DATA_PATH,
    model_path: Path | str | None = None,
    vectorizer_path: Path | str | None = None,
    review_threshold: float = REVIEW_THRESHOLD,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_misclassifications: int = 15,
) -> dict[str, Any]:
    """Run inference on the validation split and summarize accuracy and errors."""
    val_df = _load_validation_split(
        csv_path=csv_path,
        test_size=test_size,
        random_state=random_state,
    )

    y_true: list[str] = []
    y_pred: list[str] = []
    low_confidence_cases: list[dict[str, Any]] = []
    misclassifications: list[dict[str, Any]] = []
    confusion_pairs: Counter[tuple[str, str]] = Counter()
    class_totals: Counter[str] = Counter()
    class_correct: Counter[str] = Counter()

    for _, row in val_df.iterrows():
        actual_label = str(row["category"])
        raw_text = str(row["raw_text"])
        ticket_id = str(row["ticket_id"])

        pred = predict_ticket_category(
            raw_text,
            model_path=model_path,
            vectorizer_path=vectorizer_path,
            confidence_threshold=review_threshold,
        )
        predicted_label = str(pred["predicted_label"])
        confidence = pred["confidence"]
        review_required = bool(pred["review_required"])

        y_true.append(actual_label)
        y_pred.append(predicted_label)
        class_totals[actual_label] += 1

        case_record = {
            "ticket_id": ticket_id,
            "text": raw_text,
            "actual_label": actual_label,
            "predicted_label": predicted_label,
            "confidence": confidence,
            "review_required": review_required,
            "top_features": pred["top_features"],
        }

        if actual_label == predicted_label:
            class_correct[actual_label] += 1
        else:
            confusion_pairs[(actual_label, predicted_label)] += 1
            misclassifications.append(case_record)

        if review_required:
            low_confidence_cases.append(case_record)

    label_names = sorted(set(y_true) | set(y_pred))
    eval_metrics = compute_evaluation_metrics(
        y_true=y_true,
        y_pred=y_pred,
        label_names=label_names,
    )

    per_class_performance: dict[str, dict[str, Any]] = {}
    for label in label_names:
        total = int(class_totals.get(label, 0))
        correct = int(class_correct.get(label, 0))
        class_acc = round(correct / total, 4) if total > 0 else 0.0
        stats = eval_metrics["per_class"].get(label, {})
        per_class_performance[label] = {
            "support": total,
            "correct": correct,
            "accuracy": class_acc,
            "precision": stats.get("precision", 0.0),
            "recall": stats.get("recall", 0.0),
            "f1_score": stats.get("f1_score", 0.0),
        }

    top_confusion_pairs = [
        {"actual": actual, "predicted": predicted, "count": count}
        for (actual, predicted), count in confusion_pairs.most_common(10)
    ]

    total_samples = len(y_true)
    correct_count = sum(1 for a, p in zip(y_true, y_pred) if a == p)

    return {
        "total_samples": total_samples,
        "correct_count": correct_count,
        "incorrect_count": total_samples - correct_count,
        "overall_accuracy": eval_metrics["accuracy"],
        "macro_f1": eval_metrics["macro_f1"],
        "review_threshold": round(float(review_threshold), 4),
        "low_confidence_count": len(low_confidence_cases),
        "low_confidence_cases": low_confidence_cases,
        "per_class_performance": per_class_performance,
        "top_confusion_pairs": top_confusion_pairs,
        "sample_misclassifications": misclassifications[:max_misclassifications],
    }


def _format_tokens(top_features: list[dict[str, Any]]) -> str:
    """Format top_features list into a compact escaped string for HTML."""
    if not top_features:
        return "<em>none</em>"
    parts = [
        f"<code>{html.escape(str(item['token']))}</code> ({item['importance']:.3f})"
        for item in top_features[:5]
    ]
    return ", ".join(parts)


def render_dashboard_html(
    summary: dict[str, Any],
    recent_feedback: list[dict[str, Any]],
) -> str:
    """Render a standalone, Jinja2-free HTML error analysis dashboard."""
    class_rows = []
    for category, stats in summary["per_class_performance"].items():
        class_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(category)}</strong></td>"
            f"<td>{stats['support']}</td>"
            f"<td>{stats['correct']}</td>"
            f"<td>{stats['accuracy'] * 100:.1f}%</td>"
            f"<td>{stats['precision']:.3f}</td>"
            f"<td>{stats['recall']:.3f}</td>"
            f"<td>{stats['f1_score']:.3f}</td>"
            "</tr>"
        )
    class_table_body = "\n".join(class_rows) or (
        '<tr><td colspan="7" class="empty">No validation classes available.</td></tr>'
    )

    low_conf_rows = []
    for item in summary["low_confidence_cases"]:
        conf_str = (
            f"{item['confidence'] * 100:.1f}%"
            if item["confidence"] is not None
            else "N/A"
        )
        low_conf_rows.append(
            "<tr>"
            f"<td><code>{html.escape(item['ticket_id'])}</code></td>"
            f"<td>{html.escape(item['text'])}</td>"
            f"<td>{html.escape(item['actual_label'])}</td>"
            f"<td>{html.escape(item['predicted_label'])}</td>"
            f'<td><span class="badge warn">{conf_str}</span></td>'
            f"<td>{_format_tokens(item['top_features'])}</td>"
            "</tr>"
        )
    low_conf_body = "\n".join(low_conf_rows) or (
        '<tr><td colspan="6" class="empty">No low-confidence cases below threshold.</td></tr>'
    )

    misclass_rows = []
    for item in summary["sample_misclassifications"]:
        conf_str = (
            f"{item['confidence'] * 100:.1f}%"
            if item["confidence"] is not None
            else "N/A"
        )
        badge_cls = "warn" if item["review_required"] else "err"
        misclass_rows.append(
            "<tr>"
            f"<td><code>{html.escape(item['ticket_id'])}</code></td>"
            f"<td>{html.escape(item['text'])}</td>"
            f"<td>{html.escape(item['actual_label'])}</td>"
            f"<td>{html.escape(item['predicted_label'])}</td>"
            f'<td><span class="badge {badge_cls}">{conf_str}</span></td>'
            f"<td>{_format_tokens(item['top_features'])}</td>"
            "</tr>"
        )
    misclass_body = "\n".join(misclass_rows) or (
        '<tr><td colspan="6" class="empty">No misclassifications on validation set!</td></tr>'
    )

    confusion_rows = []
    for pair in summary["top_confusion_pairs"]:
        confusion_rows.append(
            "<tr>"
            f"<td>{html.escape(pair['actual'])}</td>"
            f"<td>{html.escape(pair['predicted'])}</td>"
            f"<td><strong>{pair['count']}</strong></td>"
            "</tr>"
        )
    confusion_body = "\n".join(confusion_rows) or (
        '<tr><td colspan="3" class="empty">No confusion pairs recorded.</td></tr>'
    )

    feedback_rows = []
    for fb in recent_feedback:
        corrected = fb.get("corrected_label") or "—"
        notes = fb.get("reviewer_notes") or "—"
        feedback_rows.append(
            "<tr>"
            f"<td><small>{html.escape(str(fb.get('timestamp', '')))}</small></td>"
            f"<td>{html.escape(str(fb.get('ticket_text', '')))}</td>"
            f"<td>{html.escape(str(fb.get('predicted_label', '')))}</td>"
            f"<td>{html.escape(str(fb.get('confidence', '')))}</td>"
            f"<td><strong>{html.escape(str(corrected))}</strong></td>"
            f"<td>{html.escape(str(notes))}</td>"
            "</tr>"
        )
    feedback_body = "\n".join(feedback_rows) or (
        '<tr><td colspan="6" class="empty">'
        "No reviewer feedback logged yet. Submit corrections via POST /feedback."
        "</td></tr>"
    )

    acc_pct = f"{summary['overall_accuracy'] * 100:.1f}%"
    thresh_pct = f"{summary['review_threshold'] * 100:.0f}%"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VJ Assist AI — Error Analysis &amp; Reviewer Dashboard</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --card: #ffffff;
      --text: #1e293b;
      --muted: #64748b;
      --border: #e2e8f0;
      --accent: #2563eb;
      --warn-bg: #fef3c7;
      --warn-fg: #92400e;
      --err-bg: #fee2e2;
      --err-fg: #991b1b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 24px;
    }}
    h1 {{ margin: 0; font-size: 1.6rem; }}
    .subtitle {{ color: var(--muted); margin: 4px 0 0; font-size: 0.95rem; }}
    .nav-links a {{
      display: inline-block;
      margin-left: 8px;
      padding: 8px 14px;
      border-radius: 6px;
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--accent);
      text-decoration: none;
      font-size: 0.88rem;
      font-weight: 500;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 20px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 1.8rem; font-weight: 700; margin-top: 6px; }}
    .section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 20px;
      margin-bottom: 20px;
      overflow-x: auto;
    }}
    h2 {{ margin: 0 0 12px; font-size: 1.15rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    th {{ background: #f8fafc; color: var(--muted); font-weight: 600; font-size: 0.82rem; text-transform: uppercase; }}
    .empty {{ text-align: center; color: var(--muted); padding: 20px; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
    }}
    .badge.warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
    .badge.err {{ background: var(--err-bg); color: var(--err-fg); }}
    code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 0.84rem; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>VJ Assist AI — Error Analysis &amp; Reviewer Dashboard</h1>
        <p class="subtitle">Vijay Software Solutions Pvt Ltd · Validation Audit &amp; Human-in-the-Loop Feedback</p>
      </div>
      <div class="nav-links">
        <a href="/analysis/summary">JSON Summary</a>
        <a href="/docs">Swagger Docs</a>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Validation Samples</div>
        <div class="kpi-value">{summary['total_samples']}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Overall Accuracy</div>
        <div class="kpi-value">{acc_pct}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Misclassifications</div>
        <div class="kpi-value">{summary['incorrect_count']}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Low-Confidence (&lt; {thresh_pct})</div>
        <div class="kpi-value">{summary['low_confidence_count']}</div>
      </div>
    </div>

    <div class="section">
      <h2>Class-Wise Performance</h2>
      <table>
        <thead>
          <tr>
            <th>Category</th>
            <th>Support</th>
            <th>Correct</th>
            <th>Accuracy</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1-Score</th>
          </tr>
        </thead>
        <tbody>
          {class_table_body}
        </tbody>
      </table>
    </div>

    <div class="section">
      <h2>Low-Confidence Cases (<code>review_required = true</code>, threshold &lt; {thresh_pct})</h2>
      <table>
        <thead>
          <tr>
            <th>Ticket ID</th>
            <th>Ticket Text</th>
            <th>Actual</th>
            <th>Predicted</th>
            <th>Confidence</th>
            <th>Top Contributing Keywords</th>
          </tr>
        </thead>
        <tbody>
          {low_conf_body}
        </tbody>
      </table>
    </div>

    <div class="section">
      <h2>Sample Misclassifications</h2>
      <table>
        <thead>
          <tr>
            <th>Ticket ID</th>
            <th>Ticket Text</th>
            <th>Actual Label</th>
            <th>Predicted Label</th>
            <th>Confidence</th>
            <th>Top Contributing Keywords</th>
          </tr>
        </thead>
        <tbody>
          {misclass_body}
        </tbody>
      </table>
    </div>

    <div class="section">
      <h2>Top Confusion Pairs</h2>
      <table>
        <thead>
          <tr>
            <th>Actual Label</th>
            <th>Predicted Label</th>
            <th>Count</th>
          </tr>
        </thead>
        <tbody>
          {confusion_body}
        </tbody>
      </table>
    </div>

    <div class="section">
      <h2>Recently Logged Reviewer Feedback</h2>
      <table>
        <thead>
          <tr>
            <th>Timestamp (UTC)</th>
            <th>Ticket Text</th>
            <th>Predicted Label</th>
            <th>Confidence</th>
            <th>Corrected Label</th>
            <th>Reviewer Notes</th>
          </tr>
        </thead>
        <tbody>
          {feedback_body}
        </tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
