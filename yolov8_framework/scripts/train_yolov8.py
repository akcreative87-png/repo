"""Train a YOLOv8 model using a YAML config.

This script logs experiment metadata and training metrics for reproducibility.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

from ultralytics import YOLO

from utils import ExperimentLogger, load_yaml, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 model")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-yaml", required=True, type=Path)
    return parser.parse_args()


def build_train_params(config: Dict, data_yaml: Path) -> Dict:
    model_cfg = config["model"]
    aug_cfg = config["augmentation"]
    params = {
        "data": str(data_yaml),
        "imgsz": model_cfg["imgsz"],
        "batch": model_cfg["batch"],
        "epochs": model_cfg["epochs"],
        "patience": model_cfg["patience"],
        "device": model_cfg["device"],
        "workers": model_cfg["workers"],
    }
    params.update(aug_cfg)
    return params


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    exp_cfg = config["experiment"]

    set_global_seed(exp_cfg["seed"])

    logger = ExperimentLogger(Path(exp_cfg["project_dir"]), exp_cfg["name"])
    logger.log_params({"config": config, "data_yaml": str(args.data_yaml)})

    model = YOLO(config["model"]["weights"])
    results = model.train(**build_train_params(config, args.data_yaml))

    metrics = {
        "task": "train",
        "metrics": results.metrics,
        "fitness": results.fitness,
        "save_dir": str(results.save_dir),
    }
    logger.log_metrics(metrics)

    print("Training completed.")


if __name__ == "__main__":
    main()
