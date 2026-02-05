"""Validate a trained YOLOv8 model and log metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from utils import ExperimentLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate YOLOv8 model")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data-yaml", required=True, type=Path)
    parser.add_argument("--project-dir", type=Path, default=Path("runs"))
    parser.add_argument("--experiment-name", type=str, default="validation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = ExperimentLogger(args.project_dir, args.experiment_name)

    model = YOLO(str(args.weights))
    results = model.val(data=str(args.data_yaml))

    metrics = {
        "task": "val",
        "metrics": results.metrics,
        "fitness": results.fitness,
        "save_dir": str(results.save_dir),
    }
    logger.log_metrics(metrics)

    print("Validation completed.")


if __name__ == "__main__":
    main()
