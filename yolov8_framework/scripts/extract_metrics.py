"""Extract key metrics from YOLOv8 training results.

This script reads the results.csv produced by YOLOv8 training and
summarizes precision, recall, mAP@0.5, and mAP@0.5:0.95.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract YOLOv8 metrics")
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("metrics_summary.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_csv = args.results_dir / "results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(f"results.csv not found in {args.results_dir}")

    df = pd.read_csv(results_csv)
    last_row = df.iloc[-1]
    summary = {
        "precision": float(last_row.get("metrics/precision(B)", 0.0)),
        "recall": float(last_row.get("metrics/recall(B)", 0.0)),
        "mAP_0.5": float(last_row.get("metrics/mAP50(B)", 0.0)),
        "mAP_0.5_0.95": float(last_row.get("metrics/mAP50-95(B)", 0.0)),
    }

    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Metrics summary saved to {args.output}")


if __name__ == "__main__":
    main()
