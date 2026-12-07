"""Experiment comparison utility for VJ Assist AI.

Reads ``reports/experiments.json``, sorts training runs by macro F1-score
(descending), prints a comparison table, and returns/prints the best run.

Run from the project root:
    python compare_runs.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
EXPERIMENTS_LOG_PATH = BASE_DIR / "reports" / "experiments.json"
BEST_RUN_PATH = BASE_DIR / "reports" / "best_run.json"


def load_experiments(experiments_path: Path | str = EXPERIMENTS_LOG_PATH) -> list[dict[str, Any]]:
    """Load experiment records from ``reports/experiments.json``."""
    path = Path(experiments_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Experiments log not found at '{path}'. "
            "Run 'python train_model.py' at least once first."
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"No experiment runs found in '{path}'.")

    return data


def rank_runs_by_macro_f1(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort experiment runs in descending order of macro F1-score (then accuracy)."""
    return sorted(
        runs,
        key=lambda run: (
            float(run.get("metrics", {}).get("macro_f1", 0.0)),
            float(run.get("metrics", {}).get("accuracy", 0.0)),
        ),
        reverse=True,
    )


def compare_experiments(
    experiments_path: Path | str = EXPERIMENTS_LOG_PATH,
    best_run_output_path: Path | str | None = BEST_RUN_PATH,
) -> dict[str, Any]:
    """Load, rank, and print experiment runs; return the best run summary."""
    runs = load_experiments(experiments_path)
    ranked = rank_runs_by_macro_f1(runs)
    best = ranked[0]

    print("=== VJ Assist AI - Experiment Comparison (Sorted by Macro F1) ===")
    print(f"Total runs logged: {len(ranked)}\n")
    print(
        f"{'Rank':<5} {'Run ID':<24} {'Model':<22} "
        f"{'Accuracy':<10} {'Macro F1':<10} {'Notes'}"
    )
    print("-" * 92)

    for idx, run in enumerate(ranked, start=1):
        metrics = run.get("metrics", {})
        print(
            f"{idx:<5} "
            f"{str(run.get('run_id', '')):<24} "
            f"{str(run.get('model_key', run.get('algorithm', ''))):<22} "
            f"{float(metrics.get('accuracy', 0.0)):<10.4f} "
            f"{float(metrics.get('macro_f1', 0.0)):<10.4f} "
            f"{str(run.get('notes', ''))}"
        )

    best_metrics = best.get("metrics", {})
    print("\nBest Run:")
    print(f"  Run ID    : {best.get('run_id')}")
    print(f"  Algorithm : {best.get('algorithm')}")
    print(f"  Macro F1  : {float(best_metrics.get('macro_f1', 0.0)):.4f}")
    print(f"  Accuracy  : {float(best_metrics.get('accuracy', 0.0)):.4f}")

    if best_run_output_path is not None:
        out_path = Path(best_run_output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(best, indent=2), encoding="utf-8")
        print(f"\nSaved best run summary   : {out_path}")

    return best


if __name__ == "__main__":
    compare_experiments()
